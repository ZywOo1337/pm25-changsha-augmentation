"""Date-aware evaluation with explicit target provenance; no model imports.

Legacy runs remain immutable. This module is the corrected evaluation entry
point for new analyses; final-table targets are references, not certified truth.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

REFERENCE_KINDS={'provided_final_table_unknown','archive_hourly_aggregate','verified_observation'}

def validate(dates,y,pred,reference_kind,day_window,provenance_evidence=None):
    if reference_kind not in REFERENCE_KINDS:raise ValueError('Explicit supported reference_kind is required')
    if not isinstance(day_window,str) or not day_window.strip():raise ValueError('day_window must be stated, including unknown')
    if reference_kind=='verified_observation' and not provenance_evidence:raise ValueError('Verified observation requires provenance evidence')
    raw=pd.to_datetime(np.asarray(dates),errors='raise');dt=np.asarray(raw,dtype='datetime64[ns]')
    y=np.asarray(y,float);pred=np.asarray(pred,float)
    if dt.ndim!=1 or y.ndim!=1 or pred.ndim!=1 or not len(y) or len(y)!=len(pred) or len(y)!=len(dt):raise ValueError('Nonempty equal-length one-dimensional arrays required')
    if np.isnat(dt).any() or not np.isfinite(y).all() or not np.isfinite(pred).all():raise ValueError('Missing/nonfinite dates or values cannot be silently dropped')
    days=dt.astype('datetime64[D]')
    if not np.array_equal(dt,days.astype('datetime64[ns]')):raise ValueError('Daily labels must be midnight date labels; aggregate explicitly first')
    if len(days)>1 and not np.all(np.diff(days)>np.timedelta64(0,'D')):raise ValueError('Dates must be unique and strictly increasing')
    return days,y,pred

def runs(mask,days):
    indexes=np.flatnonzero(mask);groups=[]
    for i in indexes:
        if not groups or i!=groups[-1][-1]+1 or days[i]-days[groups[-1][-1]]!=np.timedelta64(1,'D'):groups.append([int(i)])
        else:groups[-1].append(int(i))
    return [(g[0],g[-1]) for g in groups]

def scores(dates,y,pred,*,reference_kind,day_window,threshold=75.,provenance_evidence=None):
    days,y,pred=validate(dates,y,pred,reference_kind,day_window,provenance_evidence)
    if not np.isfinite(threshold):raise ValueError('Finite threshold required')
    err=pred-y;high=y>threshold;clean=~high
    rmse=lambda mask:float(np.sqrt(np.mean(err[mask]**2))) if mask.any() else None
    variance=float(np.sum((y-y.mean())**2));i=int(np.argmax(y));j=int(np.argmax(pred))
    m=dict(n=len(y),rmse_all=rmse(np.ones(len(y),bool)),rmse_high=rmse(high),rmse_clean=rmse(clean),mae=float(np.mean(abs(err))),
        bias=float(err.mean()),r2=float(1-np.sum(err**2)/variance) if variance>0 else None,n_high=int(high.sum()),n_clean=int(clean.sum()),
        false_alarm_count=int((clean&(pred>threshold)).sum()),missed_high_count=int((high&(pred<=threshold)).sum()),
        peak_observed=float(y[i]),peak_date=str(days[i]),peak_prediction=float(pred[i]),maximum_prediction=float(pred[j]),maximum_prediction_date=str(days[j]),
        global_peak_date_offset_days=int((days[j]-days[i])/np.timedelta64(1,'D')),
        reference_kind=reference_kind,day_window=day_window,threshold=float(threshold),missing_calendar_days=int((days[-1]-days[0])/np.timedelta64(1,'D'))+1-len(days))
    observed=runs(high,days);estimated=runs(pred>threshold,days);n=len(observed);k=len(estimated)
    op=[lo+int(np.argmax(y[lo:hi+1])) for lo,hi in observed];pp=[lo+int(np.argmax(pred[lo:hi+1])) for lo,hi in estimated]
    # Maximize matched event count, then minimize absolute calendar-day peak lag.
    # The dummy cost dominates every possible sum of valid lags in this series.
    max_span=int((days[-1]-days[0])/np.timedelta64(1,'D'))
    dummy=float((n+1)*(max_span+1)+1);invalid=dummy*(n+k+2)
    cost=np.full((n,k+n),invalid)
    for a,(lo,hi) in enumerate(observed):
        cost[a,k+a]=dummy
        for b,(pl,ph) in enumerate(estimated):
            if days[ph]>=days[lo]-np.timedelta64(1,'D') and days[pl]<=days[hi]+np.timedelta64(1,'D'):
                cost[a,b]=abs(int((days[pp[b]]-days[op[a]])/np.timedelta64(1,'D')))+b*1e-7
    pairs={int(a):int(b) for a,b in zip(*linear_sum_assignment(cost)) if b<k and cost[a,b]<dummy} if n else {}
    events=[]
    for a,((lo,hi),peak) in enumerate(zip(observed,op)):
        b=pairs.get(a);ppeak=pp[b] if b is not None else None
        events.append(dict(event_id=a,observed_start=str(days[lo]),observed_end=str(days[hi]),observed_peak_date=str(days[peak]),observed_peak=float(y[peak]),
            prediction_at_observed_peak=float(pred[peak]),amplitude_error_at_observed_peak=float(pred[peak]-y[peak]),matched=b is not None,
            predicted_event_id=b,predicted_peak_date=str(days[ppeak]) if b is not None else None,predicted_peak=float(pred[ppeak]) if b is not None else None,
            peak_offset_days=int((days[ppeak]-days[peak])/np.timedelta64(1,'D')) if b is not None else None))
    lag=[abs(r['peak_offset_days']) for r in events if r['matched']];weights=np.array([max(r['observed_peak']-threshold,1) for r in events]);on=np.array([r['matched'] and r['peak_offset_days']==0 for r in events],bool)
    penalty=np.array([abs(r['peak_offset_days']) if r['matched'] else 3 for r in events]);top=max(events,key=lambda r:r['observed_peak']) if n else None
    m.update(n_observed_events=n,n_predicted_events=k,n_matched_events=len(pairs),n_missed_events=n-len(pairs),n_false_predicted_events=k-len(pairs),
        event_peak_amplitude_rmse=float(np.sqrt(np.mean([r['amplitude_error_at_observed_peak']**2 for r in events]))) if n else None,
        matched_peak_time_absolute_error_sum=int(sum(lag)),matched_peak_time_mae=float(np.mean(lag)) if lag else None,
        weighted_timing_cost=float(weights@penalty/weights.sum()) if n else None,weighted_on_time_fraction=float(weights@on/weights.sum()) if n else None,
        on_time_events=int(on.sum()),on_time_fraction=float(on.mean()) if n else None,highest_event_matched=top['matched'] if top else None,highest_event_offset_days=top['peak_offset_days'] if top else None)
    return m,events

def align_by_date(reference,predictions,reference_column='reference_pm25',prediction_column='predicted_pm25'):
    """Reject loss/duplication; permit row-order changes by explicit date join."""
    a=reference[['date',reference_column]].copy();b=predictions[['date',prediction_column]].copy()
    for f in [a,b]:
        f['date']=pd.to_datetime(f.date,errors='raise')
        if f.date.isna().any() or f.date.duplicated().any():raise ValueError('Missing/duplicate date')
    if set(a.date)!=set(b.date):raise ValueError('Date coverage differs; implicit row deletion is forbidden')
    return a.merge(b,on='date',validate='one_to_one').sort_values('date').reset_index(drop=True)
