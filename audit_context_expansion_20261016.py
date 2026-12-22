"""Independent audit of frozen-context plans, recorded generation and rise fits.

No experimental planning/generation/fitting runner is imported. GAN forward is
deliberately NOT replayed: checkpoint/state, noise bank, actual mapped outputs,
all acceptance arithmetic and provenance are verified from recorded artifacts.
"""
from pathlib import Path
from collections import deque
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
import torch
from threadpoolctl import threadpool_limits
import audit_peak_rise_process_20261016 as A

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'outputs/context_expansion_20261016'
PLAN=ROOT/'diagnostics/context_expansion_design_20261016/v1_corrected_RH'
OLD=ROOT/'outputs/class_consistency_20261013'
DENSITY=ROOT/'outputs/density_rise_20261015'
FOLDS=A.FOLDS
FULL=list(A.core.FULL);PRIMITIVES=list(A.core.PRIMITIVES)
BASE=list(A.BASE);NAMES=list(A.NAMES);LAG=BASE.index('PM25_lag1')
SOURCES={};A.SOURCES=SOURCES;A.core.SOURCES=SOURCES;A.process.SOURCES=SOURCES
track=A.track;csv=A.csv;js=A.js;npz=A.npz;load=A.load;same=A.same
DIAGNOSTIC_MAX_ERROR=0.


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
        separators=(',',':'),allow_nan=False).encode()).hexdigest()


def state_sha(state):
    h=hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode()+b'\0')
        h.update(A.core.array_sha(state[key].detach().cpu().contiguous().numpy()).encode()+b'\0')
    return h.hexdigest()


def balanced(frame,rng):
    """Independent deque version of the frozen level/source round robin."""
    if len(frame)==0:return []
    events={};pointers={};queues={}
    for level in range(3):
        subset=frame.loc[frame.history_level.eq(level)]
        names=sorted(subset.context_source_unit.unique().tolist())
        events[level]=[names[k] for k in rng.permutation(len(names))]
        pointers[level]=0
        for name in names:
            queues[(level,name)]=deque(subset[subset.context_source_unit.eq(name)].sort_values(
                ['distance','context_id','donor_id'],kind='stable').index.tolist())
    first=int(rng.integers(0,3));result=[]
    while len(result)<len(frame):
        n0=len(result)
        for level in [(first+j)%3 for j in range(3)]:
            if not events[level]:continue
            for _ in range(len(events[level])):
                event=events[level][pointers[level]%len(events[level])];pointers[level]+=1
                if queues[(level,event)]:
                    result.append(queues[(level,event)].popleft());break
        assert len(result)>n0
    return result


def training_and_plan(fold):
    cutoff=FOLDS[fold][0];data=A.core.load_data(cutoff)
    prep=js(OLD/f'fold_{fold}/fold_preprocessing.json')
    inv=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv')
    quota=js(OLD/f'fold_{fold}/quota_capped_inverse.json')
    centers=csv(OLD/f'fold_{fold}/cluster_centers.csv')
    ids=inv.endpoint_id.to_numpy(int);labels=inv.cluster.to_numpy(int)
    same(ids,np.arange(7,len(data)));assert len(data)==prep['n_train']
    raw=data[PRIMITIVES].to_numpy(float);raw21=data[FULL].to_numpy(float)
    minimum=np.asarray(prep['full_minimum']);span=np.asarray(prep['full_span'])
    same(raw21.min(axis=0),minimum)
    same(np.maximum(raw21.max(axis=0)-minimum,1e-8),span)
    same(A.core.classify(data.iloc[ids],prep['selection']['selected'],centers,prep['clustering']),labels)
    history=np.stack([raw[i-7:i] for i in ids]);normal=((history-minimum[:18])/span[:18]).astype(np.float32)
    folder=PLAN/f'fold_{fold}'
    replication=js(folder/'preprocessing_replication_audit.json')
    assert replication['original_RH_clip_replicated'] and replication['full21_minimum_exact']
    assert replication['full21_span_exact'] and replication['old_float32_window_context_exact']
    assert replication['normalized_history_sha256']==A.core.array_sha(normal)
    meta=csv(folder/'training_context_metadata.csv')
    same(meta.context_id,ids);same(meta.native_AP,labels)
    same(meta.lag1,raw[ids-1,0]);same(meta.past_delta,raw[ids-1,0]-raw[ids-2,0])
    same(meta.past_rise,(raw[ids-1,0]-raw[ids-2,0])>0)
    high=np.flatnonzero(raw[:,0]>75);event_at=np.full(len(data),-1,int)
    event=-1;previous=-999
    for i in high:
        if i-previous>7:event+=1
        event_at[i]=event;previous=i
    for j,i in enumerate(ids):
        h=event_at[i-7:i];p=h[h>=0]
        history_key=f'event_{int(p[-1]):04d}' if len(p) else f'background_{(i-1)//28:04d}'
        q=event_at[i-7:i+1];q=q[q>=0]
        source=f'event_{int(q[-1]):04d}' if len(q) else f'background_{i//28:04d}'
        endpoint=f'event_{int(event_at[i]):04d}' if event_at[i]>=0 else f'background_{i//28:04d}'
        assert meta.history_source_event.iloc[j]==history_key
        assert meta.source_unit.iloc[j]==source and meta.endpoint_source_event.iloc[j]==endpoint
    mean=raw.mean(axis=0);sd=raw.std(axis=0,ddof=0);sd=np.where(sd<1e-8,1.,sd)
    ps=float(np.log1p(raw[:,0]).std(ddof=0));ps=ps if ps>=1e-8 else 1.
    pm=(np.log1p(history[:,:,0])-np.log1p(history[:,-1,0])[:,None])/ps
    chem=[1,2];met=list(range(3,18))
    chemical=((history[:,:,chem]-mean[chem])/sd[chem]).reshape(len(ids),14)
    meteorology=((history[:,:,met]-mean[met])/sd[met]).reshape(len(ids),105)
    descriptor=np.c_[pm/np.sqrt(21),chemical/np.sqrt(42),meteorology/np.sqrt(315)]
    scaler=js(folder/'history_scaler.json')
    same(scaler['mean'],mean);same(scaler['std'],sd);same(scaler['log_PM_std'],ps)
    assert scaler['feature_descriptor_sha256']==A.core.array_sha(descriptor)
    assert scaler['raw_history_sha256']==A.core.array_sha(history)
    saved=npz(folder/'eligibility_matrix.npz')
    same(saved['descriptor'],descriptor);same(saved['context_ids'],ids);same(saved['context_native_AP'],labels)
    quotas=np.asarray(quota['quotas'],int);same(saved['quotas'],quotas)
    distance=cdist(descriptor,descriptor)
    season=(data.date.iloc[ids].dt.dayofyear.to_numpy(float)/365.25)%1
    gap=abs(season[:,None]-season[None,:]);gap=np.minimum(gap,1-gap)*365.25
    source=meta.source_unit.to_numpy();phase=meta.past_rise.to_numpy(bool)
    gate=(gap<=60)&(abs(ids[:,None]-ids[None,:])>=8)&(source[:,None]!=source[None,:])&(phase[:,None]==phase[None,:])
    native=np.where(gate&(labels[:,None]==labels[None,:]),distance,np.inf)
    npos=native.argmin(axis=1);nd=native[np.arange(len(ids)),npos];finite=np.isfinite(nd)
    radius=float(np.quantile(nd[finite],.9,method='linear')) if finite.any() else None
    calibration=csv(folder/'leave_source_calibration.csv')
    same(calibration.native_neighbor_exists,finite)
    same(calibration.native_neighbor_context_id,np.where(finite,ids[npos],-1))
    same(calibration.loc[finite,'native_neighbor_distance'],nd[finite])
    candidates=csv(folder/'qualified_cross_AP_candidates.csv')
    reach=csv(folder/'AP_reachability.csv');assert len(reach)==len(quotas)
    total_candidates=0
    for target in range(len(quotas)):
        positions=np.flatnonzero(labels==target)
        score=np.where(gate[positions],distance[positions],np.inf)
        closest=positions[score.argmin(axis=0)]
        values=score[np.argmin(score,axis=0),np.arange(len(ids))]
        eligible=(labels!=target)&np.isfinite(values)&(values<=radius) if radius is not None else np.zeros(len(ids),bool)
        if not finite[positions].any():eligible[:]=False
        same(saved['eligible'][target],eligible);same(saved['anchor_position'][target],closest)
        # Infinity positions are compared as masks plus exact finite values.
        same(np.isfinite(saved['best_distance'][target]),np.isfinite(values))
        f=np.isfinite(values);same(saved['best_distance'][target,f],values[f])
        cc=candidates[candidates.requested_endpoint_AP.eq(target)]
        assert len(cc)==int(eligible.sum());total_candidates+=len(cc)
        cp=cc.context_position.to_numpy(int);dp=cc.donor_position.to_numpy(int)
        same(np.sort(cp),np.flatnonzero(eligible));same(dp,closest[cp])
        same(cc.context_id,ids[cp]);same(cc.donor_id,ids[dp]);same(cc.context_native_AP,labels[cp])
        same(cc.distance,values[cp]);same(cc.radius,np.full(len(cc),radius))
        for name,block in [('PM_shape_RMS',slice(0,7)),('chemical_RMS',slice(7,21)),('meteorology_RMS',slice(21,None))]:
            same(cc[name],np.sqrt(3)*np.linalg.norm(descriptor[dp,block]-descriptor[cp,block],axis=1),1e-14)
        assert bool(reach.iloc[target].n_eligible_cross_contexts==eligible.sum())
    assert total_candidates==len(candidates)
    plans={}
    upper=np.float32(prep['maximum'])
    if float(upper)>prep['maximum']:upper=np.nextafter(upper,np.float32(-np.inf))
    for seed in (42,2026,3407):
        plan=csv(folder/f'seed_{seed}_primary_plan.csv');assert plan.slot_id.is_unique and len(plan)==quotas.sum()
        same(np.bincount(plan.requested_endpoint_AP.to_numpy(int),minlength=len(quotas)),quotas)
        for target,q in enumerate(quotas):
            if q==0:continue
            rr=plan[plan.requested_endpoint_AP.eq(target)]
            rng=np.random.default_rng(seed+811+1009*target)
            cross=candidates[candidates.requested_endpoint_AP.eq(target)].copy()
            order=balanced(cross,rng)
            for j,row in enumerate(rr.itertuples(index=False)):
                assert row.slot_id==f'{fold}:{seed}:AP{target:03d}:{j:03d}'
                assert row.slot_number==j and row.donor_endpoint_AP==target
                c,d=int(row.context_position),int(row.donor_position)
                assert row.context_id==ids[c] and row.donor_id==ids[d]
                assert row.history_start_id==ids[c]-7 and row.history_end_id==ids[c]-1
                assert row.maximum_noise_attempts==64 and row.post_rejection_context_change_forbidden
                same(row.lag1,raw[ids[c]-1,0]);same(row.history_radius,radius)
                same(row.maximum_possible_delta,float(upper)-row.lag1)
                if j<len(order):
                    x=cross.loc[order[j]]
                    assert row.is_cross_AP and not row.fallback_native
                    assert row.context_id==x.context_id and row.donor_id==x.donor_id
                else:
                    assert row.fallback_native and not row.is_cross_AP and c==d
                    assert labels[c]==target
        plans[seed]=plan
    return dict(data=data,prep=prep,ids=ids,labels=labels,quotas=quotas,centers=centers,
        raw21=raw21,normal=normal,minimum=minimum,span=span,meta=meta,plans=plans,
        plan_audit=dict(fold=fold,radius=radius,calibration_n=int(finite.sum()),
            descriptor_and_scaler_exact=True,all_eligibility_AP_pairs_verified=len(candidates),
            level_source_round_robin_primaries_verified=True,training_RH_clip_old_context_exact=True))


def diagnostics(raw,requested,context,training):
    raw=np.asarray(raw,float);requested=np.asarray(requested,int);context=np.asarray(context,int)
    frame=pd.DataFrame(raw,columns=FULL);n=len(raw)
    finite=np.isfinite(raw).all(axis=1);assigned=np.full(n,-1,int);margin=np.full(n,np.nan)
    prep=training['prep'];centers=training['centers'];info=prep['clustering'];selected=prep['selection']['selected']
    if finite.any():
        f=frame.loc[finite]
        env=(f[selected].to_numpy(float)-np.asarray(info['feature_minimum']))/np.asarray(info['feature_span'])
        cen=(centers[selected].to_numpy(float)-np.asarray(info['feature_minimum']))/np.asarray(info['feature_span'])
        env/=np.maximum(np.linalg.norm(env,axis=1,keepdims=True),1e-8)
        cen/=np.maximum(np.linalg.norm(cen,axis=1,keepdims=True),1e-8)
        sim=np.exp(-.5*((raw[finite,0,None]-centers.PM25.to_numpy(float))/info['sigma_y'])**2)*(env@cen.T)
        assigned[finite]=sim.argmax(axis=1);other=sim.copy();q=requested[finite]
        other[np.arange(len(q)),q]=-np.inf
        margin[finite]=sim[np.arange(len(q)),q]-other.max(axis=1)
    ws=np.hypot(raw[:,9],raw[:,10]);di=raw[:,3]*ws;ri=raw[:,1]+raw[:,2]
    ew,ed,er=abs(raw[:,18]-ws),abs(raw[:,19]-di),abs(raw[:,20]-ri)
    nonnegative=[0,1,2,3,5,6,7,17]
    domain=(raw[:,nonnegative]>=0).all(axis=1)&(raw[:,4]>=0)&(raw[:,4]<=100)&(raw[:,8]>=0)&(raw[:,8]<=1)
    prior=training['raw21'][context-1]
    change=raw-prior
    with np.errstate(invalid='ignore',divide='ignore'):
        change[:,0]=np.log1p(raw[:,0])-np.log1p(prior[:,0])
    envelope=training['envelope'];lo=np.asarray(envelope['lower']);hi=np.asarray(envelope['upper']);tol=np.asarray(envelope['tolerance'])
    low=change<lo-tol;high=change>hi+tol
    failures=dict(nonfinite=~finite,AP_mismatch=assigned!=requested,domain=~domain,
        PM_training_cap=raw[:,0]>training['prep']['maximum'],identity_WS=ew>1e-4,
        identity_DI=ed>.02,identity_RI=er>.001,transition_nonfinite=~np.isfinite(change).all(axis=1),
        transition_below=low.any(axis=1),transition_above=high.any(axis=1))
    passed=~np.column_stack(list(failures.values())).any(axis=1)
    result=dict(assigned_cluster=assigned,requested_AP_margin=margin,passed=passed,
        expected_WS=ws,expected_DI=di,expected_RI_proxy=ri,
        identity_WS_abs_error=ew,identity_DI_abs_error=ed,identity_RI_abs_error=er)
    result.update({'reject_'+k:v for k,v in failures.items()})
    for j,name in enumerate(FULL):
        result['transition_'+name]=change[:,j]
        result['reject_transition_low_'+name]=low[:,j];result['reject_transition_high_'+name]=high[:,j]
    return result


def check_diagnostics(ledger,prefix,raw,requested,contexts,training):
    global DIAGNOSTIC_MAX_ERROR
    expected=diagnostics(raw,requested,contexts,training)
    for key,value in expected.items():
        actual=ledger[prefix+key].to_numpy()
        if np.asarray(value).dtype.kind=='f':
            mask=np.isfinite(value);same(np.isfinite(actual.astype(float)),mask)
            # AP dot-product batching can differ at the last floating bit.
            # Actual endpoints/noise/plan and every decision bit remain exact.
            error=same(actual[mask],value[mask],1e-12)
            DIAGNOSTIC_MAX_ERROR=max(DIAGNOSTIC_MAX_ERROR,error)
        else:same(actual,value)
    return expected


def verify_mapped(ledger,prefix,minimum,span,maximum,original_donor=None):
    scaled=ledger[[prefix+'scaled_'+k for k in PRIMITIVES]].to_numpy(np.float32)
    premap=ledger[[prefix+'premap_'+k for k in PRIMITIVES]].to_numpy(np.float32)
    # Correct map is scaled*span+minimum; two operations are deliberately
    # float32, reproducing the recorded mapping without a mapping forward.
    expected=scaled*span[:18].astype(np.float32)+minimum[:18].astype(np.float32)
    same(premap,expected)
    actual=ledger[[prefix+'actual_'+k for k in FULL]].to_numpy(np.float32)
    mapped=premap.copy()
    for j in [0,1,2,3,5,6,7,17]:mapped[:,j]=np.maximum(0,mapped[:,j])
    pmmax=np.float32(maximum)
    if float(pmmax)>float(maximum):pmmax=np.nextafter(pmmax,np.float32(-np.inf))
    mapped[:,0]=np.minimum(mapped[:,0],pmmax)
    mapped[:,4]=np.clip(mapped[:,4],0,100);mapped[:,8]=np.clip(mapped[:,8],0,1)
    same(actual[:,:18],mapped)
    same(actual[:,19],(actual[:,3]*actual[:,18]).astype(np.float32))
    same(actual[:,20],(actual[:,1]+actual[:,2]).astype(np.float32))
    if original_donor is not None:
        same(ledger[['donor_original_'+k for k in PRIMITIVES]].to_numpy(float),original_donor)
        same(ledger[['control_mapping_change_'+k for k in PRIMITIVES]].to_numpy(float),
             actual[:,:18].astype(float)-original_donor)


def generation_audit():
    assert not (RUN/'generation_integrity_audit.json').exists(),'Refusing overwrite'
    track(__file__)
    complete=js(RUN/'generation_complete.json');assert complete['completed'] and complete['seed_pair_attempts']==9
    manifest=js(PLAN/'context_plan_manifest.json')
    assert manifest['completed'] and manifest['new_fits']==0 and manifest['new_generated_rows']==0
    for path,digest in manifest['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in manifest['output_sha256'].items():assert A.core.sha(track(PLAN/path))==digest
    protocol=js(RUN/'protocol_before_generation.json')
    assert protocol['plan_root']==str(PLAN) and protocol['attempts_per_slot']==64
    assert protocol['plan_manifest_sha256']==A.core.sha(PLAN/'context_plan_manifest.json')
    assert not protocol['after_G_candidate_context_or_donor_switch'] and protocol['joint_acceptance']
    integrity=js(RUN/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():assert A.core.sha(track(path))==digest
    for path,digest in js(RUN/'code_snapshot_hashes.json').items():
        assert A.core.sha(path)==digest and A.core.sha(RUN/'code_snapshot'/Path(path).name)==digest
    summary=csv(RUN/'generation_summary.csv');assert len(summary)==9
    checks=[];plan_checks=[];all_training={}
    for fold in FOLDS:
        training=training_and_plan(fold);all_training[fold]=training;plan_checks.append(training['plan_audit'])
        data=training['data'];ids=training['ids'];raw21=training['raw21']
        changes=raw21[ids]-raw21[ids-1]
        changes[:,0]=np.log1p(raw21[ids,0])-np.log1p(raw21[ids-1,0])
        lo,hi=changes.min(axis=0),changes.max(axis=0)
        tol=np.maximum(1e-6,1e-6*np.maximum.reduce([abs(lo),abs(hi),hi-lo]))
        for seed in (42,2026,3407):
            folder=RUN/f'generation/fold_{fold}/seed_{seed}'
            q=js(folder/'paired_quality.json')
            sr=summary[summary.fold.eq(fold)&summary.seed.eq(seed)];assert len(sr)==1
            if sr.iloc[0].status=='runtime_failed':
                assert not q['paired_qualified'] and q['neither_new_arm_may_be_fitted']
                checks.append(dict(fold=fold,seed=seed,status='recorded_runtime_failure',qualified=False));continue
            pre=js(folder/'pre_forward_integrity.json')
            assert pre['before_generator_or_mapping_forward']
            assert Path(pre['plan_source_path']).resolve()==(PLAN/f'fold_{fold}/seed_{seed}_primary_plan.csv').resolve()
            for filename,key in [('resolved_slot_plan.csv','resolved_plan_sha256'),('transition_envelope.json','transition_envelope_file_sha256'),('slot_noise_bank.npz','noise_bank_file_sha256')]:
                assert A.core.sha(folder/filename)==pre[key]
            assert A.core.sha(pre['plan_source_path'])==pre['plan_source_sha256']==q['plan_sha256']
            plan=csv(folder/'resolved_slot_plan.csv');sourceplan=training['plans'][seed]
            for column in sourceplan:
                if sourceplan[column].isna().all():assert plan[column].isna().all()
                else:same(plan[column],sourceplan[column])
            same(plan.requested_cluster,sourceplan.requested_endpoint_AP)
            same(plan.donor_endpoint_id,sourceplan.donor_id)
            same(plan.context_native_cluster,sourceplan.context_native_AP)
            envelope=js(folder/'transition_envelope.json');training['envelope']=envelope
            same(envelope['lower'],lo);same(envelope['upper'],hi);same(envelope['tolerance'],tol)
            assert envelope['training_transition_sha256']==A.core.array_sha(changes)
            assert envelope['training_endpoint_ids_sha256']==A.core.array_sha(ids)
            assert canonical(envelope)==pre['transition_envelope_content_sha256']==q['transition_envelope_sha256']
            noise=npz(folder/'slot_noise_bank.npz')['noise']
            assert noise.shape==(len(plan),64,8) and noise.dtype==np.float32
            assert A.core.array_sha(noise)==pre['noise_bank_array_sha256']==q['noise_bank_sha256']
            noise_seeds=[]
            for j,slot in enumerate(plan.slot_id):
                text=f'context_expansion_20261016/v1/independent-slot-noise|{fold}|{seed}|{slot}'
                ns=int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')%(2**63-1)
                expected=torch.randn(64,8,generator=torch.Generator(device='cpu').manual_seed(ns),dtype=torch.float32).numpy()
                same(noise[j],expected);noise_seeds.append(ns)
            checkpoint=OLD/f'fold_{fold}/seed_{seed}/class_and_moments/checkpoints/epoch_100.pt'
            state=torch.load(track(checkpoint),map_location='cpu',weights_only=True)
            receipt=q['checkpoint']
            assert state['epoch']==receipt['epoch']==100 and receipt['checkpoint_sha256']==A.core.sha(checkpoint)
            assert state_sha(state['generator'])==receipt['generator_state_sha256']
            assert state_sha(state['mapping'])==receipt['mapping_state_sha256']
            assert canonical(state['config'])==receipt['config_sha256']
            same(state['mapping']['full_minimum'].numpy(),training['minimum'].astype(np.float32))
            same(state['mapping']['full_span'].numpy(),training['span'].astype(np.float32))
            assert q['input_receipt']['context_sha256']==A.core.array_sha(training['normal'])
            ledger=csv(folder/'all_candidate_attempts.csv');slots=csv(folder/'slot_summary.csv')
            assert len(slots)==len(plan)
            requested=ledger.requested_cluster.to_numpy(int);contexts=ledger.context_id.to_numpy(int)
            donor_ids=ledger.donor_endpoint_id.to_numpy(int)
            plan_index={str(slot):i for i,slot in enumerate(plan.slot_id)}
            ledger_index=np.asarray([plan_index[str(slot)] for slot in ledger.slot_id],int)
            same(contexts,plan.context_id.to_numpy(int)[ledger_index])
            same(donor_ids,plan.donor_endpoint_id.to_numpy(int)[ledger_index])
            same(requested,plan.requested_cluster.to_numpy(int)[ledger_index])
            control_raw=ledger[['control_actual_'+k for k in FULL]].to_numpy(float)
            cd=check_diagnostics(ledger,'control_',control_raw,requested,contexts,training)
            verify_mapped(ledger,'control_',training['minimum'],training['span'],training['prep']['maximum'],data.iloc[donor_ids][PRIMITIVES].to_numpy(float))
            attempted=ledger.generator_attempted.to_numpy(bool)
            same(ledger.attempted,attempted)
            gledger=ledger.loc[attempted]
            if len(gledger):
                gan_raw=gledger[['gan_actual_'+k for k in FULL]].to_numpy(float)
                gd=check_diagnostics(gledger,'gan_',gan_raw,requested[attempted],contexts[attempted],training)
                verify_mapped(gledger,'gan_',training['minimum'],training['span'],training['prep']['maximum'])
                row_ids=ledger_index[attempted];attempt_ids=gledger.attempt_index.to_numpy(int)
                same(gledger[[f'noise_{k}' for k in range(8)]].to_numpy(np.float32),noise[row_ids,attempt_ids])
            passed=np.zeros(len(plan),bool);accepted_attempt=np.full(len(plan),-1,int);gcounts=np.zeros(len(plan),int)
            for i,row in plan.iterrows():
                ll=ledger[ledger.slot_id.eq(row.slot_id)]
                assert len(ll)>=1 and ll.context_id.eq(row.context_id).all()
                assert ll.donor_endpoint_id.eq(row.donor_endpoint_id).all()
                control_pass=bool(ll.control_passed.iloc[0]);same(ll.control_passed,np.full(len(ll),control_pass))
                if not control_pass:
                    assert len(ll)==1 and not ll.generator_attempted.iloc[0] and ll.attempt_index.iloc[0]==-1
                    assert ll.static_control_rejection.iloc[0] and not ll.pair_accepted.iloc[0]
                else:
                    assert ll.generator_attempted.all() and len(ll)<=64
                    same(ll.attempt_index.to_numpy(int),np.arange(len(ll)))
                    good=ll.gan_passed.to_numpy(bool)
                    if good.any():
                        assert good[-1] and good.sum()==1
                        passed[i]=True;accepted_attempt[i]=len(ll)-1
                    else:assert len(ll)==64
                    same(ll.pair_accepted,good);gcounts[i]=len(ll)
                same(slots.loc[i,'G_candidates_evaluated'],gcounts[i])
                assert str(slots.noise_seed.iloc[i])==str(noise_seeds[i])
                assert slots.noise_bank_row_sha256.iloc[i]==A.core.array_sha(noise[i])
            same(slots.pair_accepted,passed);same(slots.accepted_attempt,accepted_attempt)
            selected=np.flatnonzero(passed)
            accepted=npz(folder/'paired_accepted_arrays.npz')
            same(accepted['slot_id'],selected);same(accepted['context_id'],plan.context_id.to_numpy(int)[selected])
            same(accepted['target_AP'],plan.requested_cluster.to_numpy(int)[selected])
            same(accepted['donor_endpoint_id'],plan.donor_endpoint_id.to_numpy(int)[selected])
            same(accepted['plan_slot_id'],plan.slot_id.to_numpy(str)[selected])
            qualities={}
            for arm,key in [('context_gan','gan_full21'),('context_donor','donor_full21')]:
                frame=csv(folder/arm/'generated.csv');same(frame[FULL].to_numpy(np.float32),accepted[key])
                for col,array in [('slot_id',selected),('context_id',accepted['context_id']),('requested_cluster',accepted['target_AP']),('assigned_cluster',accepted['target_AP']),('donor_endpoint_id',accepted['donor_endpoint_id'])]:same(frame[col],array)
                same(frame.synthetic_weight,np.full(len(frame),.25))
                for k,i in enumerate(selected):
                    ll=ledger[ledger.slot_id.eq(plan.slot_id.iloc[i])&ledger.pair_accepted]
                    assert len(ll)==1
                    prefix='gan_' if arm=='context_gan' else 'control_'
                    same(frame[FULL].iloc[k].to_numpy(np.float32),ll[[prefix+'actual_'+c for c in FULL]].iloc[0].to_numpy(np.float32))
                if len(frame):
                    frame[FULL]=frame[FULL].astype(np.float32)
                    quality=A.core.physical_quality(frame,data,int(training['quotas'].sum()))
                    A.core.check_numbers(quality,q['quality'][arm])
                else:
                    quality=dict(passed=False,quota_complete=False,n_generated=0,reason='empty generation')
                    assert q['quality'][arm]==quality
                qualities[arm]=quality
            quota_complete=bool(passed.all());qualified=bool(quota_complete and all(x['passed'] for x in qualities.values()))
            assert q['paired_qualified']==qualified and q['quota_complete']==quota_complete
            assert q['n_accepted_pair']==len(selected) and q['generator_candidates_evaluated']==int(gcounts.sum())
            assert q['static_control_rejection_slots']==int((~slots.control_passed.to_numpy(bool)).sum())
            assert q['accepted_cross_AP_slots']==int(plan.context_cross_AP.to_numpy(bool)[selected].sum())
            assert not q['context_switched_after_G_evaluation'] and not q['donor_switched_after_G_evaluation']
            assert not q['whole_pool_reseed_or_reselection'] and q['either_pool_failure_blocks_both_downstream_fits']
            assert bool(sr.iloc[0].paired_qualified)==qualified
            completion=csv(folder/'quota_completion.csv')
            same(completion.requested,training['quotas'])
            same(completion.accepted,np.bincount(accepted['target_AP'],minlength=len(training['quotas'])))
            for path,digest in js(folder/'generated_output_hashes.json').items():assert A.core.sha(track(folder/path))==digest
            checks.append(dict(fold=fold,seed=seed,qualified=qualified,requested=len(plan),accepted=len(selected),
                attempted_G=int(gcounts.sum()),static_control_reject=int((~slots.control_passed.to_numpy(bool)).sum()),
                independent_slot_noise_and_joint_first_acceptance_verified=True,
                all_recorded_candidate_AP_domain_identity_transition_rejections_recomputed=True,
                actual_mapped_output_arithmetic_verified_without_G_forward=True,
                checkpoint_state_and_input_history_SHA_verified=True))
        print(f'Generation audit completed fold {fold}; no G forward or fitting.',flush=True)
    assert len(checks)==9
    assert complete['paired_qualified']==sum(c['qualified'] for c in checks)
    assert all(A.core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,GAN_forward_calls_by_audit=0,
        GAN_forward_replayed=False,recorded_state_noise_mapped_outputs_and_acceptance_arithmetic_verified=True,
        plan_and_calibration_independently_reconstructed=True,plan_checks=plan_checks,generation_checks=checks,
        all9_planned_seed_pairs_reported=True,no_outer_or_test_numeric_parse=True,
        no_post_rejection_context_or_donor_switch=True,no_reseed_or_quality_repair=True,
        real_RH_preprocessing_and_original_minmax_context_exact=True,
        continuous_diagnostic_max_abs_error=DIAGNOSTIC_MAX_ERROR,
        continuous_diagnostic_abs_tolerance=1e-12,all_acceptance_rejection_flags_exact=True,
        sources_unchanged=True,source_sha256=SOURCES,auditor_script_sha256=A.core.sha(__file__))
    (RUN/'generation_integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_sha256','plan_checks')},ensure_ascii=False,indent=2))
    return result


def prediction_audit():
    raise RuntimeError('Prediction audit assembly pending final fit artifacts. No fitting permitted.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generation-only',action='store_true')
    parser.add_argument('--predictions',action='store_true')
    args=parser.parse_args()
    assert args.generation_only != args.predictions,'Choose exactly one audit stage'
    with threadpool_limits(4):
        if args.generation_only:generation_audit()
        else:prediction_audit()
