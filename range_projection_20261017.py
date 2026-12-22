"""Training-prefix-only repair of failed GAN candidate slots.

This is a deterministic post-generation extension, not another trained GAN.
Only originally exhausted slots are altered. Previously accepted slots and the
fixed 64 noise trials per slot are retained. Empirical historical bounds are
not chemical laws, and all derived fields, AP and hard checks are re-evaluated.
"""
from __future__ import annotations
import run_seasonal_hybrid_pilot_20261017 as base
import numpy as np
import pandas as pd


def hard_checks(raw, positions, requested, bundle, centers, info):
    finite,domain,identities=base.identity_domain(raw)
    peak=raw[:,0]<=float(bundle['train_full'][:,0].max())
    inferred=np.full(len(raw),-1,dtype=np.int64)
    if finite.any():
        inferred[finite]=base.ex.classify_generated(pd.DataFrame(raw[finite],columns=base.FULL),
                                                   base.ENV,centers,info)
    ap=inferred==requested
    prev=bundle['previous_full'][positions]
    delta=raw-prev
    delta[:,0]=np.log1p(np.maximum(raw[:,0],0))-np.log1p(prev[:,0])
    history=((delta>=bundle['bounds_lo']-bundle['tolerance'])&
             (delta<=bundle['bounds_hi']+bundle['tolerance'])).all(1)
    accepted=finite&domain&identities&peak&ap&history
    return dict(finite=finite,domain=domain,identities=identities,peak=peak,AP=ap,
                history=history,accepted=accepted,inferred_AP=inferred)


def project_primitives(raw, previous, bundle):
    """Coordinate projection in18 primitive fields, then exact derived identities.

    Uses the exact existing hard history interval, moves floating point bounds
    inward by one representable float, and intersects with variable domains.
    PM interval is transformed from the existing log1p difference bounds.
    Coupled WS/DI/RI historical constraints are checked afterwards, not assumed.
    """
    lo=previous[:18]+bundle['bounds_lo'][:18]-bundle['tolerance'][:18]
    hi=previous[:18]+bundle['bounds_hi'][:18]+bundle['tolerance'][:18]
    lo[0]=np.expm1(np.log1p(previous[0])+bundle['bounds_lo'][0]-bundle['tolerance'][0])
    hi[0]=min(np.expm1(np.log1p(previous[0])+bundle['bounds_hi'][0]+bundle['tolerance'][0]),
              float(bundle['train_full'][:,0].max()))
    for j,name in enumerate(base.PRIMITIVES):
        if name in {'PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP'}:lo[j]=max(lo[j],0.)
    for name,upper in [('RH',100.),('TCC',1.)]:
        j=base.PRIMITIVES.index(name);lo[j]=max(lo[j],0.);hi[j]=min(hi[j],upper)
    if not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo>hi).any():
        raise ValueError('Empty/nonfinite domain/history intersection; no fallback to real endpoint')
    inside_lo=np.nextafter(lo,hi);inside_hi=np.nextafter(hi,lo)
    equal=lo==hi;inside_lo[equal]=lo[equal];inside_hi[equal]=hi[equal]
    primitive=np.clip(raw[:,:18],inside_lo,inside_hi)
    ws=np.hypot(primitive[:,9],primitive[:,10])
    result=np.column_stack([primitive,ws,primitive[:,3]*ws,primitive[:,1]+primitive[:,2]])
    return result,lo,hi


def repair_pool(original, original_chosen, plan, bundle, centers, info):
    n,trials=plan['noise'].shape[:2]
    assert n==109 and trials==64 and original.shape==(n*trials,21)
    positions=np.repeat(plan['source_positions'],trials)
    requested=np.repeat(plan['requested_AP'],trials)
    before=hard_checks(original,positions,requested,bundle,centers,info)
    bm=before['accepted'].reshape(n,trials)
    chosen=np.where(bm.any(1),bm.argmax(1),-1)
    np.testing.assert_array_equal(chosen,original_chosen)
    failed=np.flatnonzero(chosen<0)
    result=original.copy();projected=np.zeros(len(result),bool)
    for slot in failed:
        rows=np.arange(slot*trials,(slot+1)*trials)
        previous=bundle['previous_full'][plan['source_positions'][slot]]
        result[rows],_,_=project_primitives(original[rows],previous,bundle)
        projected[rows]=True
    after=hard_checks(result,positions,requested,bundle,centers,info)
    am=after['accepted'].reshape(n,trials)
    repaired_chosen=np.where(am.any(1),am.argmax(1),-1)
    assert np.array_equal(result[~projected],original[~projected])
    assert np.array_equal(repaired_chosen[chosen>=0],chosen[chosen>=0])
    changed=np.abs(result[:,:18]-original[:,:18])>0
    stats=dict(n_requested=n,n_before=int((chosen>=0).sum()),n_accepted=int((repaired_chosen>=0).sum()),
        n_repair_slots=len(failed),raw_candidates_reused=len(original),extra_GAN_forward_calls=0,
        projected_candidate_rows=int(projected.sum()),changed_primitive_values=int(changed.sum()),
        changed_fields={name:int(changed[:,j].sum()) for j,name in enumerate(base.PRIMITIVES)},
        prior_accepted_slots_unchanged=True,hard_criteria_unchanged=True,
        qualified=bool((repaired_chosen>=0).all()),
        no_real_endpoint_fallback=True,no_current_validation_target_read=True)
    return dict(raw=result,source_positions=positions,requested_AP=requested,projected_rows=projected,
                original_chosen_trial=chosen,chosen_trial=repaired_chosen,**after),stats
