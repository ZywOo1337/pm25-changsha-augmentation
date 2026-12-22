"""Pre-issue state anchoring; all targets remain strictly future supervision."""
from pathlib import Path
import numpy as np
import pandas as pd
import forecast_trajectory_20261025 as prior

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_retention_20261026'
ARMS=['RATIO_RAW','RATIO_SHAPE','LINEAR_ARX','PERSIST_6h']

def anchor_row(pm, i):
    end=i*24-3; start=end-167
    if start<0 or end>=len(pm):return 5.,'floor_no_full_window'
    w=pm[start:end+1]
    if np.isfinite(w[-6:,0]).sum()>=4:
        value=np.nanmean(w[-6:,0]); source='local_recent6_mean'
    elif np.isfinite(w[-24:,0]).any():
        v=w[-24:,0]; value=v[np.flatnonzero(np.isfinite(v))[-1]];source='local_last24_value'
    elif np.isfinite(w[:,0]).any():
        value=np.nanmean(w[:,0]);source='local_past168_partial_mean'
    elif np.isfinite(w[-24:,1:]).any():
        value=np.nanmean(w[-24:,1:]);source='regional_recent24_partial_mean'
    elif np.isfinite(w).any():
        value=np.nanmean(w);source='regional_past168_partial_mean'
    else:return 5.,'floor_no_observation'
    return max(float(value),5.),source

def shape_inputs(x, anchor):
    """Divide only concentration-valued PM features, preserving missingness/ages."""
    out=x.copy()
    for c in out:
        if c.startswith(('CS_','XT_','ZZ_')) and 'count24_' not in c and not c.endswith('last_age_hours'):
            out[c]=out[c]/anchor
    return out

def load():
    dates,pm,target,frame,sets,cal,hours=prior.load()
    anchors=[anchor_row(pm,i) for i in range(len(dates))]
    a=np.array([r[0] for r in anchors]);sources=[r[1] for r in anchors]
    raw=sets['ENV'];shape=shape_inputs(raw,a)
    return dates,pm,target,frame,{'RAW':raw,'SHAPE':shape},cal,hours,a,sources

def predict(models, x, anchor, arm):
    if arm=='PERSIST_6h':blocks=np.repeat(np.asarray(anchor)[:,None],4,axis=1)
    elif arm=='LINEAR_ARX':blocks=np.maximum(models[0].predict(x),0.)
    else:
        ratio=np.maximum(np.column_stack([m.predict(x) for m in models]),0.)
        blocks=ratio*np.asarray(anchor)[:,None]
    return blocks.mean(axis=1),np.repeat(blocks,6,axis=1)
