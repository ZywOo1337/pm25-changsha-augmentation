"""Fixed, observed-past environmental encodings for the existing 38 inputs.

This module has no model fitting, sampling, scaling or file I/O. Its daily input
must already reproduce the original RH clipping. Context IDs are positional
endpoint indices; their history is strictly t-7 through t-1, oldest first.
"""
import numpy as np
import pandas as pd

RAW_ENV17=['MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10',
    'U100','V100','U500','V500','U850','V850','TP']
WINDOW=7
SLOPE_DAY_OFFSETS=np.arange(-3.,4.)
SLOPE_DENOMINATOR=28.
DIMENSIONS={'raw':157,'stats':71}


def _encoding(encoding):
    if encoding not in DIMENSIONS:
        raise ValueError("encoding must be 'raw' or 'stats'")


def history_windows(daily,context_ids):
    """Return finite float64 [N,7,17] windows from actual daily observations.

    A floating-point or boolean context ID is rejected, even if its numerical
    value could be cast to an integer. No clipping, imputing, or sorting occurs.
    """
    if not isinstance(daily,pd.DataFrame) or not daily.columns.is_unique:
        raise ValueError('daily must be a DataFrame with unique columns')
    required=['date',*RAW_ENV17]
    if any(name not in daily.columns for name in required):
        raise ValueError('daily requires date and all17 original environment variables')
    if len(daily)<WINDOW+1:
        raise ValueError('at least8 daily rows are required')
    dates=pd.to_datetime(daily['date'],errors='raise')
    if dates.isna().any() or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError('daily dates must be unique, ordered and finite')
    if not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        raise ValueError('daily observations must be continuous at one-day intervals')
    ids=np.asarray(context_ids)
    if ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or np.issubdtype(ids.dtype,np.bool_):
        raise ValueError('context IDs must be a one-dimensional integer array')
    if len(ids) and ((ids<WINDOW).any() or (ids>=len(daily)).any()):
        raise ValueError('every context must have seven complete observed past days')
    raw=daily[RAW_ENV17].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError('real daily environmental values must be finite')
    rh=raw[:,RAW_ENV17.index('RH')]
    if (rh<0).any() or (rh>100).any():
        raise ValueError('daily must reproduce original RH.clip(0,100) before this function')
    if not len(ids):
        return np.empty((0,WINDOW,len(RAW_ENV17)),dtype=np.float64)
    history=np.stack([raw[int(i)-WINDOW:int(i)] for i in ids])
    assert history.shape==(len(ids),WINDOW,len(RAW_ENV17))
    return history


def feature_names(base38,encoding):
    """Return original38 followed by the fixed environmental encoding names."""
    _encoding(encoding)
    base=list(base38)
    if len(base)!=38 or len(set(base))!=38 or base[:17]!=RAW_ENV17:
        raise ValueError('base38 must preserve the original38 names and first17 order')
    if encoding=='raw':
        extra=[f'{name}_environment_lag{lag}' for lag in range(7,0,-1) for name in RAW_ENV17]
    else:
        extra=[f'{name}_environment_past_mean3' for name in RAW_ENV17 if name!='TP']
        extra += [f'{name}_environment_past_slope7' for name in RAW_ENV17]
    names=base+extra
    if len(names)!=DIMENSIONS[encoding] or len(set(names))!=len(names):
        raise ValueError('environment encoding names must be unique')
    return names


def augment(x38,history,encoding):
    """Append raw119 or summary33 features without changing original38 values.

    stats uses arithmetic means of t-3..t-1 for16 variables (TP omitted because
    TP_past_sum3 already supplies it), then OLS slopes across all17 variables on
    t-7..t-1. The slope's unit is the source variable's unit per day.
    """
    _encoding(encoding)
    x=np.asarray(x38,dtype=np.float64);h=np.asarray(history,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=38 or h.shape!=(len(x),WINDOW,len(RAW_ENV17)):
        raise ValueError('expected aligned [N,38] inputs and [N,7,17] histories')
    if not np.isfinite(x).all() or not np.isfinite(h).all():
        raise ValueError('all original and added input values must be finite')
    if encoding=='raw':
        extra=h.reshape(len(h),WINDOW*len(RAW_ENV17))
    else:
        mean=h[:,-3:,:].mean(axis=1)
        columns=[i for i,name in enumerate(RAW_ENV17) if name!='TP']
        slope=np.einsum('ntv,t->nv',h,SLOPE_DAY_OFFSETS)/SLOPE_DENOMINATOR
        extra=np.column_stack([mean[:,columns],slope])
    result=np.column_stack([x,extra])
    assert result.shape==(len(x),DIMENSIONS[encoding])
    np.testing.assert_array_equal(result[:,:38],x)
    return result
