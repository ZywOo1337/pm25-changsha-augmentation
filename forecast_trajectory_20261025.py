"""Forecast future PM trajectories from fixed pre-issue inputs only."""
from pathlib import Path
import numpy as np
import pandas as pd
import run_forecast_recency_sensitivity_20261024 as rec
import forecast_daily_pipeline_20261022 as daily

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_trajectory_20261025'
OLD=rec.OUT
ENV=['DI','RI_proxy','NO2','MDA8','BLH','WS','RH']
ARMS={'PM_DAILY':('PM',24),'PM_BLOCK6':('PM',6),'PM_HOUR24':('PM',1),
      'ENV_DAILY':('ENV',24),'ENV_BLOCK6':('ENV',6)}

def environment_inputs(frame):
    if not pd.to_datetime(frame.Date).diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError('Keep complete calendar')
    values={}
    for col in ENV:
        for lag in [2,3]:values[f'env_{col}_lag{lag}']=frame[col].shift(lag)
        values[f'env_{col}_mean_lag2to8']=pd.concat([frame[col].shift(k) for k in range(2,9)],axis=1).mean(axis=1)
    return pd.DataFrame(values)

def targets(pm,n):
    out=np.full((n,24),np.nan)
    for i in range(n):
        a=pm[i*24+1:i*24+25,0]
        # A partial final day is retained as missing; no cap crossing or reconstruction.
        out[i,:len(a)]=a
    return out

def load():
    dates,pm,t=rec.load();frame,stamps=daily.load()
    assert frame.Date.tolist()==list(dates)
    oldcal=pd.read_csv(OLD/'calendar_manifest.csv',float_precision='round_trip')
    assert oldcal.date.tolist()==list(dates)
    x=pd.read_csv(OLD/'features_PM_history_3h.csv',float_precision='round_trip')
    assert len(x)==len(dates)
    # Full independent-from-cache rebuilding verifies that CSV order matches the clock.
    rebuilt=pd.DataFrame([rec.feature_row(pm,i,3)[0] for i in range(len(dates))])
    assert x.columns.tolist()==rebuilt.columns.tolist()
    np.testing.assert_allclose(x,rebuilt,rtol=0,atol=0,equal_nan=True)
    env=environment_inputs(frame);yy=targets(pm,len(dates));complete=np.isfinite(yy).all(axis=1)
    cal=oldcal.copy();cal['complete24_target']=complete
    cal['future_hours_available']=np.isfinite(yy).sum(axis=1)
    cal['latest_env_input_day']=pd.to_datetime(dates)-pd.Timedelta(days=2)
    cal['latest_env_source_stamp']=stamps.shift(2)
    cal['latest_env_buffered_available']=stamps.shift(2)+pd.Timedelta(hours=24)
    ready=cal.paired_input_available.to_numpy(bool)
    assert (cal.latest_env_buffered_available[ready]<=pd.to_datetime(cal.date[ready])).all()
    return dates,pm,t,frame,{'PM':x,'ENV':pd.concat([x,env],axis=1)},cal,yy

def make_model_targets(hourly,width):
    if not np.isfinite(hourly).all():raise ValueError('Complete24 labels required during all new fits')
    return hourly.reshape(len(hourly),24//width,width).mean(axis=2)

def predict_components(models,x,width):
    p=np.column_stack([np.maximum(m.predict(x),0) for m in models])
    trajectory=np.repeat(p,width,axis=1)
    # This averaging is always all24 equal weights, independent of observed labels/masks.
    return trajectory.mean(axis=1),trajectory
