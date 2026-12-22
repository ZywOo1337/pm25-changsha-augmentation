"""Validated, date-aware feature entry point; no training or Torch imports.

legacy_replay reproduces frozen experiments. project_inputs is for a separately
refitted experiment and may not be silently passed to a legacy checkpoint.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

CAP='2021-02-21'
CITIES=['长沙','湘潭','株洲']
ENV='MDA8 NO2 BLH RH SLP SSR T2m TCC U10 V10 U100 V100 U500 V500 U850 V850 TP WS DI RI_proxy'.split()
RAW=['PM25']+ENV[:17]
POLICIES={'legacy_replay','reject_invalid','project_inputs'}

def daily_dates(values):
    """Date-only labels: never silently convert a timezone or round a time."""
    v=pd.Series(values,dtype=str)
    if not v.str.fullmatch(r'\d{4}-\d{2}-\d{2}').all():
        raise ValueError('Use explicit YYYY-MM-DD date labels; resolve timezones before aggregation')
    d=pd.to_datetime(v,errors='raise')
    if d.isna().any() or d.duplicated().any() or not d.is_monotonic_increasing:
        raise ValueError('Dates must be nonmissing, unique, and increasing')
    if len(d)==0 or d.max()>pd.Timestamp(CAP):
        raise ValueError('Empty input or numeric access beyond the approved cap')
    return d.to_numpy(dtype='datetime64[D]')

def load_frames(prefix):
    frames={}
    for city in CITIES:
        p=Path(prefix)/f'{city}.csv'
        labels=pd.read_csv(p,usecols=['Date'],dtype=str)
        daily_dates(labels.Date)
        frame=pd.read_csv(p,float_precision='round_trip')
        if frame.Date.tolist()!=labels.Date.tolist():raise ValueError('Input changed while reading')
        frames[city]=frame
    return frames

def feature_names():
    return ENV+[f'PM25_lag{i}' for i in [1,2,3]]+['PM25_past_mean3','PM25_past_mean7','PM25_past_std7']+[
        f'change1_{x}' for x in ENV]+[f'N{k}_PM25_{s}' for k in [1,2] for s in ['lag1','lag2','lag3','past_delta1']]+[
        'N1_PM25_same_day','N2_PM25_same_day','target_CS','target_XT','target_ZZ',
        'other_NO2_mean','other_DI_mean','other_RI_proxy_mean','contrast_NO2','contrast_DI','contrast_RI_proxy']

def assemble(frames,*,physical_policy):
    if physical_policy not in POLICIES:raise ValueError('Explicit supported physical_policy required')
    if set(frames)!=set(CITIES):raise ValueError('Exactly the three named city frames are required')
    date_arrays=[daily_dates(frames[c].Date) for c in CITIES]
    dates=date_arrays[0]
    if any(not np.array_equal(dates,d) for d in date_arrays[1:]):raise ValueError('City date coverage/order differs')
    if len(dates)<8 or np.any(np.diff(dates)!=np.timedelta64(1,'D')):
        raise ValueError('Seven-day history needs a continuous daily calendar; fill/reindex explicitly first')
    raw=[frames[c].copy(deep=True).reset_index(drop=True) for c in CITIES]
    if any(not np.isfinite(f[RAW].to_numpy(float)).all() for f in raw):raise ValueError('Nonfinite physical input')
    original_y=np.column_stack([f.PM25.to_numpy(float) for f in raw]);changes=[]
    for city,f in zip(CITIES,raw):
        for col in ['PM25','MDA8','RH']:
            proposed=f[col].clip(0,100 if col=='RH' else None)
            bad=proposed.to_numpy()!=f[col].to_numpy()
            for i in np.flatnonzero(bad):
                changes.append(dict(city=city,date=f.Date.iloc[i],column=col,before=float(f[col].iloc[i]),after=float(proposed.iloc[i])))
            if bad.any() and physical_policy=='reject_invalid':raise ValueError(f'Invalid {city} {col}; choose an explicit repair policy')
            if physical_policy=='project_inputs' or col=='RH':f[col]=proposed
        f['WS']=np.hypot(f.U10,f.V10);f['DI']=f.BLH*f.WS;f['RI_proxy']=f.NO2+f.MDA8
    ids=np.arange(7,len(dates));X=np.zeros((len(ids),3,65));base=np.zeros((len(ids),3))
    for c,f in enumerate(raw):
        pm=f.PM25;env=f[ENV].to_numpy(float);past=pm.shift(1)
        history=np.column_stack([pm.shift(k).to_numpy()[ids] for k in [1,2,3]]+[
            past.rolling(3).mean().to_numpy()[ids],past.rolling(7).mean().to_numpy()[ids],past.rolling(7).std(ddof=0).to_numpy()[ids]])
        peers=[p for p in range(3) if p!=c];other_history=[]
        for p in peers:
            y=raw[p].PM25.to_numpy()
            other_history.extend([y[ids-1],y[ids-2],y[ids-3],y[ids-1]-y[ids-2]])
        current=np.column_stack([raw[p].PM25.to_numpy()[ids] for p in peers])
        X[:,c,:56]=np.column_stack([env[ids],history,env[ids]-env[ids-1],*other_history,current])
        X[:,c,56+c]=1.;base[:,c]=current.mean(axis=1)
        chem=np.mean([raw[p][['NO2','DI','RI_proxy']].to_numpy()[ids] for p in peers],axis=0)
        X[:,c,59:62]=chem;X[:,c,62:]=env[ids][:,[1,18,19]]-chem
    if not np.isfinite(X).all():raise ValueError('Feature construction produced nonfinite values')
    return dict(dates=dates[ids].astype(str),X=X,y=original_y[ids],base=base,
        physical_policy=physical_policy,input_changes=changes,feature_names=feature_names(),
        task='same_day_estimation',current_target_PM25_in_own_inputs=False,
        future_environment_in_inputs=False,reference_kind='provided_final_table_unknown',day_window='unknown')

def query_features(frames,*,city,date,physical_policy):
    """One city's inference row; its current PM target may be missing.

    Extract exactly the previous seven days and current day. The temporary zero
    for the hidden current target cannot enter that city's features/baseline.
    No other target-city row from this temporary masked table is exposed.
    """
    if city not in CITIES:raise ValueError('Unknown target city')
    daily_dates([date]);start=str((pd.Timestamp(date)-pd.Timedelta(days=7)).date())
    masked={}
    for c in CITIES:
        f=frames[c].loc[frames[c].Date.between(start,date)].copy()
        if c==city:f.loc[f.Date==date,'PM25']=0.
        masked[c]=f
    a=assemble(masked,physical_policy=physical_policy);c=CITIES.index(city)
    if len(a['dates'])!=1 or a['dates'][0]!=date:raise ValueError('Query history incomplete')
    return dict(date=date,city=city,X=a['X'][0,c].copy(),base=float(a['base'][0,c]),
        physical_policy=physical_policy,feature_names=a['feature_names'])

def forward_json(model,X):
    """Pure numerical CatBoost replay; independently checked against .cbm."""
    x=np.asarray(X,np.float32);result=np.zeros(len(x))
    mapping={r['feature_index']:r['flat_feature_index'] for r in model['features_info']['float_features']}
    for tree in model['oblivious_trees']:
        idx=np.zeros(len(x),np.int64)
        for bit,s in enumerate(tree.get('splits') or []):
            if s['split_type']!='FloatFeature':raise ValueError('Unsupported model split')
            idx+=(x[:,mapping[s['float_feature_index']]]>np.float32(s['border'])).astype(np.int64)*(2**bit)
        result+=np.asarray(tree['leaf_values'])[idx]
    scale,bias=model['scale_and_bias']
    if len(bias)!=1:raise ValueError('Only single-target regressors supported')
    return scale*result+bias[0]

def predict_frozen_C(a,model_root,fold,seed):
    if a['physical_policy']!='legacy_replay':raise ValueError('Changed preprocessing requires refitting; frozen C expects legacy_replay')
    if a['feature_names']!=feature_names() or a['X'].shape!=(len(a['dates']),3,65):
        raise ValueError('Feature schema/order differs from the frozen checkpoint')
    start,end={'2018':('2018-03-01','2019-02-28'),'2019':('2019-03-01','2020-02-29'),'2020':('2020-03-01',CAP)}[str(fold)]
    ix=np.flatnonzero((a['dates']>=start)&(a['dates']<=end))
    if a['dates'][ix].tolist()!=pd.date_range(start,end).strftime('%Y-%m-%d').tolist():raise ValueError('Incomplete evaluation period')
    root=Path(model_root);pred=[]
    for role,width in [('L56_local',56),('R59_shared_residual',59)]:
        folder=root/f'final_experts/seed_{seed}/fold_{fold}/{role}'
        model=json.loads((folder/'model.json').read_text(encoding='utf-8'))
        z=forward_json(model,a['X'][ix,0,:width])
        if role=='R59_shared_residual':z+=a['base'][ix,0]
        pred.append(np.maximum(z,0))
    with np.load(root/f'meta_models/seed_{seed}/fold_{fold}/C_oof_simplex/model.npz',allow_pickle=False) as z:theta=z['theta'].copy()
    if len(theta)!=2 or min(theta)<-1e-9 or theta.sum()>1+1e-9:raise ValueError('Invalid simplex checkpoint')
    b=np.maximum(a['base'][ix,0],0)
    p=np.maximum(b+theta[0]*(pred[0]-b)+theta[1]*(pred[1]-b),0)
    # Returned predictions contain no target/reference column.
    return pd.DataFrame(dict(date=a['dates'][ix],seed=int(seed),fold=str(fold),arm='C_oof_simplex',
        predicted_pm25=p,local_expert=pred[0],shared_expert=pred[1],neighbour_base=b,
        expert_envelope_upper=np.maximum.reduce([b,*pred])))
