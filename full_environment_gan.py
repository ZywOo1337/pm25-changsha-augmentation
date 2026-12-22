"""Complete joint environmental GAN with a shared differentiable PM bound.

This is an explicit extension. With the common hard PM bound the peak soft
penalty is inactive; the paired soft-loss effect is DI/RI covariance only.
"""
from __future__ import annotations

import run_experiment as ex
import numpy as np
import pandas as pd
import torch
from torch import nn

PRIMITIVES = ["PM25", "MDA8", "NO2", "BLH", "RH", "SLP", "SSR", "T2m", "TCC",
              "U10", "V10", "U100", "V100", "U500", "V500", "U850", "V850", "TP"]
FULL_NAMES = PRIMITIVES + ["WS", "DI", "RI_proxy"]
PREDICTORS = FULL_NAMES[1:]


def float32_upper_bound(maximum):
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError("A finite positive training maximum is required.")
    upper = np.float32(maximum)
    if float(upper) > maximum:
        upper = np.nextafter(upper, np.float32(-np.inf))
    return float(upper)


class BoundedGenerator(ex.Generator):
    def __init__(self, dimensions, cfg, class_means=None):
        super().__init__(dimensions, cfg, class_means)
        self.register_buffer("pm_minimum", torch.tensor(cfg["pm_minimum"], dtype=torch.float32))
        self.register_buffer("pm_span", torch.tensor(cfg["pm_span"], dtype=torch.float32))
        self.register_buffer("pm_upper", torch.tensor(float32_upper_bound(cfg["pm_maximum"]), dtype=torch.float32))

    def forward(self, context, noise, labels=None):
        _, (hidden, _) = self.lstm(context)
        inputs = [hidden[-1], noise]
        base = context[:, -1]
        if self.class_conditioning:
            if labels is None:
                raise ValueError("Training regime labels are required.")
            inputs.append(self.embedding(labels))
            base = self.class_means[labels]
        residual = self.output(torch.cat(inputs, dim=1))
        primitive = base + residual
        # Anchor in physical concentration before taking logit. A zero residual
        # preserves the class mean except for tiny safeguards at exact endpoints.
        fraction = ((base[:,0]*self.pm_span+self.pm_minimum)/self.pm_upper).clamp(1e-4,1-1e-4)
        bounded_pm = self.pm_upper*torch.sigmoid(torch.logit(fraction)+residual[:,0])
        pm_scaled = (bounded_pm-self.pm_minimum)/self.pm_span
        return torch.cat([pm_scaled[:,None],primitive[:,1:]],dim=1)


class FullEnvironmentalMap(nn.Module):
    def __init__(self, minimum, span, maximum):
        super().__init__()
        self.names = list(PRIMITIVES)
        self.full_names = list(FULL_NAMES)
        self.register_buffer("full_minimum",torch.as_tensor(minimum,dtype=torch.float32))
        self.register_buffer("full_span",torch.as_tensor(span,dtype=torch.float32))
        self.register_buffer("pm_upper",torch.tensor(float32_upper_bound(maximum),dtype=torch.float32))

    def forward(self, primitive_scaled):
        raw = primitive_scaled*self.full_span[:len(PRIMITIVES)]+self.full_minimum[:len(PRIMITIVES)]
        cols=[]
        nonnegative={"PM25","MDA8","NO2","BLH","SLP","SSR","T2m","TP"}
        for i,name in enumerate(PRIMITIVES):
            column=raw[:,i]
            if name in nonnegative:
                column=torch.relu(column)
            if name=="PM25":
                column=column.clamp_max(self.pm_upper)
            if name=="RH":
                column=column.clamp(0,100)
            if name=="TCC":
                column=column.clamp(0,1)
            cols.append(column)
        raw=torch.stack(cols,dim=1)
        pos={name:i for i,name in enumerate(PRIMITIVES)}
        ws=torch.linalg.vector_norm(torch.stack([raw[:,pos["U10"]],raw[:,pos["V10"]]],dim=1),ord=2,dim=1)
        di=raw[:,pos["BLH"]]*ws
        ri=raw[:,pos["NO2"]]+raw[:,pos["MDA8"]]
        full_raw=torch.cat([raw,ws[:,None],di[:,None],ri[:,None]],dim=1)
        return (full_raw-self.full_minimum)/self.full_span,full_raw


def accepted_physics(frame, train, requested_total):
    """Inspect the actual accepted set in double precision, without repairing it."""
    if not len(frame):
        return dict(passed=False,quota_complete=False,n_generated=0,reason="empty generation")
    raw=frame[FULL_NAMES].to_numpy(dtype=np.float64)
    finite=bool(np.isfinite(raw).all())
    y=frame.PM25.to_numpy(dtype=np.float64)
    di=frame.DI.to_numpy(dtype=np.float64)
    ri=frame.RI_proxy.to_numpy(dtype=np.float64)
    ws=frame.WS.to_numpy(dtype=np.float64)
    expected_ws=np.hypot(frame.U10.to_numpy(dtype=np.float64),frame.V10.to_numpy(dtype=np.float64))
    expected_di=frame.BLH.to_numpy(dtype=np.float64)*expected_ws
    expected_ri=frame.NO2.to_numpy(dtype=np.float64)+frame.MDA8.to_numpy(dtype=np.float64)
    values=dict(n_generated=len(frame),quota_complete=len(frame)==requested_total,finite=finite,
        corr_pm_di=float(np.corrcoef(y,di)[0,1]),corr_pm_ri_proxy=float(np.corrcoef(y,ri)[0,1]),
        peak_exceedance_rate=float((y>float(train.PM25.max())).mean()),generated_peak=float(y.max()),
        generated_pm_mean=float(y.mean()),generated_pm_std=float(y.std()),
        identity_WS_max_abs_error=float(np.max(np.abs(ws-expected_ws))),
        identity_DI_max_abs_error=float(np.max(np.abs(di-expected_di))),
        identity_RI_max_abs_error=float(np.max(np.abs(ri-expected_ri))),
        class_mismatch_rate=float((frame.requested_cluster!=frame.assigned_cluster).mean()),
        upper_saturation_rate=float((y>=float(train.PM25.max())*.999).mean()))
    domain_ok=bool((frame[["PM25","MDA8","NO2","BLH","SLP","SSR","T2m","TP"]].to_numpy(dtype=np.float64)>=0).all()
        and frame.RH.between(0,100).all() and frame.TCC.between(0,1).all())
    values["domain_passed"]=domain_ok
    values["passed"]=bool(values["quota_complete"] and finite and domain_ok and
        values["corr_pm_di"]<=0 and values["corr_pm_ri_proxy"]>=0 and
        values["peak_exceedance_rate"]==0 and values["class_mismatch_rate"]==0 and
        values["identity_WS_max_abs_error"]<=1e-4 and values["identity_DI_max_abs_error"]<=.02 and
        values["identity_RI_max_abs_error"]<=.001 and values["generated_pm_std"]>1e-6)
    for key,value in list(values.items()):
        if isinstance(value,float) and not np.isfinite(value):
            values[key]=None
    return values


def generate_fixed_set(g, mapping, context, eligible_ids, labels, counts, quotas, selected,
                       centers, cluster_info, cfg, seed, device):
    rng=np.random.default_rng(seed+811)
    torch.manual_seed(seed+811)
    if not len(context)==len(eligible_ids)==len(labels):
        raise ValueError("Context, endpoint IDs and endpoint labels must align.")
    frames,records=[],[]
    for cluster,quota in enumerate(quotas):
        if quota==0:
            continue
        choices=np.flatnonzero(labels==cluster)
        if not len(choices):
            records.append(dict(cluster=cluster,requested=int(quota),accepted=0,
                attempted=0,nonfinite_candidates=0,reason="no continuous training history"))
            continue
        accepted,attempted,nonfinite=0,0,0
        for _ in range(cfg["generation_max_rounds"]):
            if accepted>=quota:
                break
            size=min(1024,max(128,(quota-accepted)*3))
            chosen=rng.choice(choices,size=size,replace=True)
            c=torch.as_tensor(context[chosen],dtype=torch.float32,device=device)
            with torch.no_grad():
                _,raw=mapping(g(c,torch.randn(size,cfg["noise_dim"],device=device),
                    torch.full((size,),cluster,dtype=torch.long,device=device)))
            frame=pd.DataFrame(raw.cpu().numpy(),columns=FULL_NAMES)
            finite=np.isfinite(frame.to_numpy()).all(axis=1)
            nonfinite+=int((~finite).sum())
            inferred=np.full(size,-1,dtype=int)
            if finite.any():
                inferred[finite]=ex.classify_generated(frame.loc[finite],selected,centers,cluster_info)
            mask=(inferred==cluster)&finite
            # This safeguard is intentionally float64; sigmoid + map already
            # guarantee the bound, so it should never reject a finite candidate.
            mask &= frame.PM25.to_numpy(dtype=np.float64)<=cfg["pm_maximum"]
            good=np.flatnonzero(mask)[:quota-accepted]
            frame=frame.iloc[good].copy()
            frame["context_id"]=eligible_ids[chosen[good]]
            frame["requested_cluster"]=cluster
            frame["assigned_cluster"]=inferred[good]
            frames.append(frame)
            accepted+=len(frame)
            attempted+=size
        records.append(dict(cluster=cluster,requested=int(quota),accepted=int(accepted),
                            attempted=attempted,nonfinite_candidates=nonfinite))
    result=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=FULL_NAMES+["context_id","requested_cluster","assigned_cluster"])
    return result,pd.DataFrame(records)
