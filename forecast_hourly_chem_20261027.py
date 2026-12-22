"""Historical co-pollutant features for issue-time forecast; not physical laws."""
from pathlib import Path
import numpy as np
import pandas as pd
import forecast_retention_20261026 as retention

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_hourly_chem_20261027'
CITIES=['CS','XT','ZZ']
FIELDS=['NO2','O3_8h']
ARMS=['CHEM_LOCAL','CHEM_REGION']

def load_hourly():
    with np.load(retention.prior.rec.SRC,allow_pickle=False) as z:
        dates=z['dates'];assert dates[-1]==retention.prior.daily.CAP and np.all(dates<=retention.prior.daily.CAP)
        assert z['cities'].tolist()==retention.prior.daily.prior.CITIES
        names=z['fields'].tolist();a=z['hourly'][:,:,:,[names.index(s) for s in FIELDS]].reshape(-1,3,2)
    return dates,a

def feature_row(a,i):
    end=i*24-3;start=end-23
    window=a[start:end+1] if start>=0 and end<len(a) else np.full((24,3,2),np.nan)
    out={}
    for c,city in enumerate(CITIES):
        for f,field in enumerate(FIELDS):
            b=window[:,c,f];recent=b[-6:];previous=b[-12:-6]
            def mean(x,n):return float(np.nanmean(x)) if np.isfinite(x).sum()>=n else np.nan
            last=np.flatnonzero(np.isfinite(b));m=mean(recent,4);prev=mean(previous,4)
            prefix=f'{city}_{field}_hist_'
            out[prefix+'mean6']=m;out[prefix+'mean24']=mean(b,20);out[prefix+'delta6']=m-prev
            out[prefix+'count6']=int(np.isfinite(recent).sum());out[prefix+'count24']=int(np.isfinite(b).sum())
            out[prefix+'last_age']=float(26-last[-1]) if len(last) else np.nan
    return out

def feature_sets(chem,base):
    local=[c for c in chem if c.startswith('CS_')]
    return {'CHEM_LOCAL':pd.concat([base,chem[local]],axis=1),
            'CHEM_REGION':pd.concat([base,chem],axis=1)}
