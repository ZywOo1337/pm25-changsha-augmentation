"""Explicit extensions to the patent quota rule, with unchanged legacy default."""
from __future__ import annotations
import numpy as np


def allocate_with_caps(counts, total, exponent=1.0, cap_multiplier=None, available=None):
    counts = np.asarray(counts, dtype=float)
    if total<0 or np.any(counts<=0) or exponent<0:
        raise ValueError("Invalid allocation parameters.")
    capacities = np.full(len(counts),total,dtype=int)
    if cap_multiplier is not None:
        capacities = np.minimum(capacities,np.floor(counts*cap_multiplier).astype(int))
    if available is not None:
        capacities = np.minimum(capacities,np.asarray(available,dtype=int))
    if capacities.sum()<total:
        raise ValueError("Requested total exceeds explicit pool or class capacities.")
    weights = counts**(-exponent)
    quotas = np.zeros(len(counts),dtype=int)
    while quotas.sum()<total:
        active = quotas<capacities
        remainder = total-int(quotas.sum())
        ideal = remainder*weights[active]/weights[active].sum()
        increments = np.minimum(np.floor(ideal).astype(int),capacities[active]-quotas[active])
        indices = np.flatnonzero(active)
        quotas[indices]+=increments
        remaining = total-int(quotas.sum())
        if remaining==0:
            break
        free = indices[quotas[indices]<capacities[indices]]
        # If capping consumed a large deficit, redistribute before remainder rounding.
        if np.any(np.floor(ideal).astype(int)>increments):
            continue
        fractions = ideal-np.floor(ideal)
        ordered = indices[np.argsort(-fractions,kind="stable")]
        ordered = ordered[quotas[ordered]<capacities[ordered]]
        quotas[ordered[:remaining]]+=1
    return quotas


POLICIES = {
    "patent_inverse": {"exponent":1.0,"cap_multiplier":None},
    "tempered": {"exponent":0.5,"cap_multiplier":None},
    "capped_inverse": {"exponent":1.0,"cap_multiplier":3.0},
    "capped_tempered": {"exponent":0.5,"cap_multiplier":3.0},
}
