"""Forecast-only adapter: target-day observations never enter inference features."""
from pathlib import Path
import numpy as np
import pandas as pd
import aligned_reference_pipeline_20261021 as prior

ROOT=Path(__file__).resolve().parent
CAP=prior.CAP
FOLDS=prior.FOLDS
SEEDS=[42,2026,3407]
PRIMITIVES=prior.PRIMITIVES
FULL=prior.FULL
NEIGH=['XT_PM','ZZ_PM']
LAGS=list(range(2,9))
PUBLICATION_BUFFER_HOURS=24
CALENDAR_FEATURES=['known_doy_sin','known_doy_cos']
POLLUTANTS=['PM25','NO2','MDA8']

def load():
    refs={c:prior.read_prefix(prior.REF/f'{c}.csv') for c in prior.CITIES}
    old=prior.read_prefix(prior.OLD/'长沙.csv')
    dates=old.Date.to_numpy()
    assert all(np.array_equal(r.Date,dates) for r in refs.values())
    f=old[['Date']+PRIMITIVES].copy()
    for name,col in [('PM25','PM25_archived_mean'),('NO2','NO2_archived_mean'),('MDA8','MDA8_published_end')]:
        f[name]=refs['长沙'][col]
    f['RH']=f.RH.clip(0,100)
    f['WS']=np.hypot(f.U10,f.V10);f['DI']=f.BLH*f.WS;f['RI_proxy']=f.NO2+f.MDA8
    for name,city in zip(NEIGH,['湘潭','株洲']):f[name]=refs[city].PM25_archived_mean
    timestamps=pd.to_datetime(refs['长沙'].source_stamp_last)
    assert all(np.array_equal(r.source_stamp_last,refs['长沙'].source_stamp_last) for r in refs.values())
    return f,timestamps

def names(columns):return [f'{c}_lag{lag}' for lag in LAGS for c in columns]+CALENDAR_FEATURES

FEATURE_SETS={
    'H_CS':names(['PM25']),
    'H_poll_local':names(POLLUTANTS),
    'H_poll_region':names(POLLUTANTS+NEIGH),
    'H_env_local':names(FULL),
    'H_full':names(FULL+NEIGH),
}

def make_inputs(frame):
    dates=pd.to_datetime(frame.Date)
    if not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():raise ValueError('Keep the complete daily calendar')
    values={f'{c}_lag{lag}':frame[c].shift(lag).to_numpy() for lag in LAGS for c in FULL+NEIGH}
    phase=2*np.pi*(dates.dt.dayofyear.to_numpy()-1)/365.25
    values.update(known_doy_sin=np.sin(phase),known_doy_cos=np.cos(phase))
    return pd.DataFrame(values,index=frame.index)[FEATURE_SETS['H_full']]

def availability(frame,source_times,x):
    dates=pd.to_datetime(frame.Date)
    feature_available=pd.concat([source_times.shift(lag)+pd.Timedelta(hours=PUBLICATION_BUFFER_HOURS) for lag in LAGS],axis=1)
    last=feature_available.max(axis=1)
    ready=feature_available.notna().all(axis=1)&last.le(dates)&np.isfinite(x).all(axis=1)
    target=np.isfinite(frame.PM25)
    return pd.DataFrame({'date':frame.Date,'issue_time':dates,'latest_input_day':dates-pd.Timedelta(days=min(LAGS)),
        'latest_raw_source':source_times.shift(min(LAGS)), 'latest_buffered_available':last,
        'target_source_last':source_times,'input_available':ready,'target_available':target,
        'evaluable':ready&target,'full_target_state_available':np.isfinite(frame[FULL]).all(axis=1)})

def fold_ids(calendar,fold):
    _,cutoff,start,stop=fold
    train=calendar.evaluable&calendar.date.le(cutoff)&calendar.target_source_last.le(pd.Timestamp(cutoff)+pd.Timedelta(hours=23))
    gan=train&calendar.full_target_state_available
    evaluate=calendar.date.between(start,stop)
    return np.flatnonzero(train),np.flatnonzero(gan),np.flatnonzero(evaluate)

def self_checks(frame,source_times):
    x=make_inputs(frame);cal=availability(frame,source_times,x)
    candidates=np.flatnonzero(cal.evaluable.to_numpy())
    queries=candidates[np.linspace(0,len(candidates)-1,9,dtype=int)]
    for i in queries:
        changed=frame.copy()
        # Mutate every current/future observation, including target, weather and neighbours.
        changed.loc[i:,FULL+NEIGH]=987654.321
        xx=make_inputs(changed)
        np.testing.assert_array_equal(x.iloc[i],xx.iloc[i])
        assert cal.latest_raw_source.iloc[i]<=cal.issue_time.iloc[i]-pd.Timedelta(hours=24)
        for lag in LAGS:
            assert pd.Timestamp(frame.Date.iloc[i])-pd.Timestamp(frame.Date.iloc[i-lag])==pd.Timedelta(days=lag)
    # A missing calendar day cannot be replaced by the next available row.
    i=int(queries[len(queries)//2]);changed=frame.copy();changed.loc[i-4,'PM25']=np.nan
    assert pd.isna(make_inputs(changed).loc[i,'PM25_lag4'])
    return {'passed':True,'queried_dates':frame.Date.iloc[queries].tolist(),
        'all_target_and_future_values_hidden_from_features':True,'calendar_gaps_not_compressed':True,
        'no_target_day_or_lag1_observations':True,'buffered_available_no_later_than_issue':True,
        'limitation':'24h publication buffer is a declared assumption, not measured publication-latency evidence; upstream weather CTGAN scope remains unverified'}

def independent_inputs(frame,indices,columns):
    """Date-key reconstruction, independent of pandas.shift feature generation."""
    dates=pd.to_datetime(frame.Date);lookup={d:i for i,d in enumerate(dates)};rows=[]
    for i in indices:
        row=[]
        for name in columns:
            if name.startswith('known_doy_'):
                phase=2*np.pi*(dates.iloc[i].dayofyear-1)/365.25
                row.append(np.sin(phase) if name.endswith('sin') else np.cos(phase))
            else:
                base,lag=name.rsplit('_lag',1);j=lookup[dates.iloc[i]-pd.Timedelta(days=int(lag))]
                row.append(float(frame.loc[j,base]))
        rows.append(row)
    return np.asarray(rows,float)

evaluate_calendar=prior.evaluate_calendar
