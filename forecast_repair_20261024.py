"""Causal daily forecasting with incomplete observed histories; no target filling."""
from pathlib import Path
import numpy as np
import pandas as pd
import forecast_daily_pipeline_20261022 as prior

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_repair_20261024'
OLD=ROOT/'outputs/forecast_daily_pilot_20261022'
PROCESS=['PM25','XT_PM','ZZ_PM','NO2','MDA8','DI','RI_proxy','RH','T2m','BLH','WS','TP']

def make_inputs(frame):
    raw=prior.make_inputs(frame)
    extra={}
    for col in PROCESS:
        # Ascending age, in calendar days; absent observations remain NaN.
        a=raw[[f'{col}_lag{k}' for k in prior.LAGS]]
        valid=a.notna().to_numpy()
        have=valid.any(axis=1)
        pos=valid.argmax(axis=1)
        last=a.to_numpy()[np.arange(len(a)),pos].copy();last[~have]=np.nan
        age=np.asarray(prior.LAGS,float)[pos];age[~have]=np.nan
        extra[f'{col}_last']=last;extra[f'{col}_age']=age
        extra[f'{col}_count7']=valid.sum(axis=1)
        extra[f'{col}_mean3']=a.iloc[:,:3].mean(axis=1)
        extra[f'{col}_mean7']=a.mean(axis=1)
        extra[f'{col}_min7']=a.min(axis=1);extra[f'{col}_max7']=a.max(axis=1)
        extra[f'{col}_recent_old_delta']=a.iloc[:,:3].mean(axis=1)-a.iloc[:,3:].mean(axis=1)
        extra[f'{col}_curvature']=a.iloc[:,0]-2*a.iloc[:,1]+a.iloc[:,2]
        # Regression against actual calendar offsets, never compressed observed rows.
        tt=np.where(valid,-np.asarray(prior.LAGS)[None,:],np.nan)
        tmean=pd.DataFrame(tt).mean(axis=1).to_numpy()
        centered=tt-tmean[:,None];v=a.to_numpy();ym=a.mean(axis=1).to_numpy()
        numerator=np.nansum(centered*(v-ym[:,None]),axis=1)
        denom=np.nansum(centered**2,axis=1)
        extra[f'{col}_slope7']=np.divide(numerator,denom,out=np.full(len(a),np.nan),where=denom>0)
    for lag in prior.LAGS:
        for city in prior.NEIGH:extra[f'{city}_minus_CS_lag{lag}']=raw[f'{city}_lag{lag}']-raw[f'PM25_lag{lag}']
    ext=pd.DataFrame(extra,index=frame.index)
    full=pd.concat([raw,ext],axis=1)
    poll=prior.POLLUTANTS+prior.NEIGH
    sets={'M_native':list(raw.columns),
          'M_process':list(full.columns),
          'M_compact':prior.names(poll)+list(ext.columns),
          'M_poll':prior.names(poll)+[c for c in ext if any(c.startswith(p+'_') for p in poll)]}
    return full,sets

def calendar(frame,times,x):
    raw=prior.make_inputs(frame);old=prior.availability(frame,times,raw)
    stamp=pd.concat([times.shift(k)+pd.Timedelta(hours=24) for k in prior.LAGS],axis=1)
    ready=stamp.notna().all(axis=1)&stamp.max(axis=1).le(pd.to_datetime(frame.Date))
    pmcols=[f'{c}_lag{k}' for c in ['PM25']+prior.NEIGH for k in prior.LAGS]
    ready &= raw[pmcols].notna().any(axis=1)
    out=old.copy();out['previous_evaluable']=old.evaluable
    out['input_available']=ready
    out['evaluable']=ready&out.target_available
    out['recovered']=out.evaluable&~out.previous_evaluable
    return out

def train_ids(cal,fold):
    return np.flatnonzero(cal.evaluable & cal.date.le(fold[1]) & cal.target_source_last.le(pd.Timestamp(fold[1])+pd.Timedelta(hours=23)))

def forecast_one(model,columns,frame,times,target_date):
    dates=pd.to_datetime(frame.Date);q=pd.Timestamp(target_date)
    matches=np.flatnonzero(dates.eq(q))
    if len(matches)!=1:raise ValueError('Need a unique target row in an uninterrupted calendar')
    i=int(matches[0]);visible=frame.copy()
    visible.loc[dates.ge(q),prior.FULL+prior.NEIGH]=np.nan
    x,_=make_inputs(visible);cal=calendar(visible,times,x)
    if not cal.input_available.iloc[i]:raise ValueError('No available recent PM observations or timestamps')
    return float(max(0,model.predict(x.iloc[[i]][columns])[0]))
