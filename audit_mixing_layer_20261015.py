"""Independent no-fit audit of the fixed mixing-layer representation experiment.

No experiment runner functions are imported. Training arrays, boundaries,
physical identities, selection and metrics are reconstructed with NumPy.
"""
from pathlib import Path
import hashlib
import json
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/mixing_layer_20261015'
OLD = ROOT/'outputs/class_consistency_20261013'
HIGH = ROOT/'outputs/high_concentration_optimization_20261014'
QOUT = ROOT/'outputs/quantile_tail_optimization_20261014'
SOURCE = ROOT/'data/supplied_data.csv'
PRIMITIVES = ['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
FULL = PRIMITIVES+['WS','DI','RI_proxy']
HISTORY = ['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
NAMES = FULL[1:]+HISTORY
INPUT_NAMES = NAMES+['BLH_lag1']
TAIL_NAMES = INPUT_NAMES+['log_H_ratio','PM_dilution_proxy']
OBJECTIVES = ['original_hgb','mixing_hgb','proxy_routed','proxy_unrouted','training_selected']
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path)
    SOURCES[str(path)] = sha(path)
    return path


def read(path):
    return json.loads(tracked(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(tracked(path),float_precision='round_trip')


def load(path):
    return joblib.load(tracked(path))


def same(left,right,tol=1e-10):
    left,right = np.asarray(left),np.asarray(right)
    assert left.shape == right.shape,(left.shape,right.shape)
    if left.dtype.kind in 'OSUb' or right.dtype.kind in 'OSUb':
        np.testing.assert_array_equal(left,right)
        return 0.
    error = float(np.max(abs(left-right))) if left.size else 0.
    assert np.isfinite(error) and error <= tol,(error,tol)
    return error


def array_sha(values):
    values = np.ascontiguousarray(values)
    return hashlib.sha256(str(values.dtype).encode()+str(values.shape).encode()+values.tobytes()).hexdigest()


def semantic_hash(value):
    digest = hashlib.sha256()
    def append(v):
        digest.update((type(v).__module__+'.'+type(v).__qualname__).encode())
        if isinstance(v,np.ndarray):
            digest.update(str(v.shape).encode())
            if v.dtype.names:
                for name in v.dtype.names:
                    digest.update(name.encode());append(v[name])
            elif v.dtype.hasobject:
                for item in v.flat:append(item)
            else:
                digest.update(v.dtype.str.encode());digest.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v,dict):
            for key in sorted(v,key=str):append(key);append(v[key])
        elif isinstance(v,(list,tuple)):
            digest.update(str(len(v)).encode())
            for item in v:append(item)
        elif isinstance(v,(str,int,float,bool,type(None),np.generic)):
            digest.update(repr(v).encode())
        elif hasattr(v,'__dict__'):
            append(vars(v))
        else:
            digest.update(str(v).split(' object at ')[0].encode() if isinstance(v,type) else b'no-python-state')
    append(value)
    return digest.hexdigest()


def check_numbers(expected,stored,tol=1e-10):
    maximum = 0.
    for key,value in expected.items():
        assert key in stored,key
        other = stored[key]
        if value is None:
            assert other is None or pd.isna(other),(key,value,other)
        elif isinstance(value,(bool,str)):
            assert value == other,(key,value,other)
        else:
            difference = abs(float(value)-float(other))
            assert difference <= tol*max(1.,abs(float(value))),(key,value,other,difference)
            maximum = max(maximum,difference)
    return maximum


def load_data(end):
    # Only the date inventory is read for the full file. Numeric fields stop at
    # the required prefix; no old-test target column values are parsed.
    tracked(SOURCE)
    dates = pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert dates.is_monotonic_increasing and dates.is_unique
    frame = pd.read_csv(SOURCE,nrows=int(dates.le(end).sum()),float_precision='round_trip')
    frame['date'] = pd.to_datetime(frame.Date.astype(str),format='%Y%m%d')
    assert frame.date.max() == pd.Timestamp(end)
    assert frame.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    frame['RH'] = frame.RH.clip(0,100)
    frame['WS'] = np.hypot(frame.U10,frame.V10)
    frame['DI'] = frame.BLH*frame.WS
    frame['RI_proxy'] = frame.NO2+frame.MDA8
    previous = frame.PM25.shift(1)
    frame['PM25_lag1'] = previous
    frame['PM25_lag2'] = frame.PM25.shift(2)
    frame['PM25_lag3'] = frame.PM25.shift(3)
    frame['PM25_past_mean3'] = previous.rolling(3,min_periods=3).mean()
    frame['PM25_past_mean7'] = previous.rolling(7,min_periods=7).mean()
    frame['PM25_past_std7'] = previous.rolling(7,min_periods=7).std(ddof=0)
    frame['BLH_lag1'] = frame.BLH.shift(1)
    return frame


def independent_bounds(prefix):
    height = prefix.BLH.to_numpy(float)
    assert len(height)>1 and np.isfinite(height).all() and (height>0).all()
    assert prefix.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    floor = float(height.min())
    safe = np.maximum(height,floor)
    ratios = safe[:-1]/safe[1:]
    return dict(h_floor=floor,r_min=float(ratios.min()),r_max=float(ratios.max()))


def independent_features(frame,bounds):
    x27 = frame[INPUT_NAMES].to_numpy(float)
    height = x27[:,NAMES.index('BLH')]
    previous = x27[:,-1]
    assert np.isfinite(x27).all()
    assert (height>=0).all() and (previous>0).all()
    safe_h = np.maximum(height,bounds['h_floor'])
    safe_previous = np.maximum(previous,bounds['h_floor'])
    safe_ratio = safe_previous/safe_h
    ratio = np.clip(safe_ratio,bounds['r_min'],bounds['r_max'])
    log_ratio = -np.log(ratio)
    proxy = x27[:,NAMES.index('PM25_lag1')]*ratio
    x29 = np.column_stack([x27,log_ratio,proxy])
    assert np.isfinite(x29).all()
    trace = dict(height_raw=height,previous_height_raw=previous,
        height_safe=safe_h,previous_height_safe=safe_previous,
        safe_height_ratio_raw=safe_ratio,height_ratio=ratio,
        log_H_ratio=log_ratio,PM_dilution_proxy=proxy,
        current_height_floored=height<bounds['h_floor'],
        previous_height_floored=previous<bounds['h_floor'],
        ratio_clipped_low=safe_ratio<bounds['r_min'],ratio_clipped_high=safe_ratio>bounds['r_max'])
    return x27,x29,trace


def metrics(y,p):
    error=p-y;high=y>75;pred_high=p>75
    tp=int((high&pred_high).sum());fp=int((~high&pred_high).sum());fn=int((high&~pred_high).sum())
    sse=float(error@error);sst=float((y-y.mean())@(y-y.mean()))
    result=dict(n=len(y),n_pollution=int(high.sum()),rmse_all=float(np.sqrt(np.mean(error**2))),
        mae=float(np.mean(abs(error))),r2=float(1-sse/sst),bias_all=float(error.mean()),
        n_negative_prediction=int((p<0).sum()),largest_5_error_SSE_fraction=float(np.sort(error**2)[-5:].sum()/sse),
        pollution_precision=tp/(tp+fp) if tp+fp else 0.,pollution_recall=tp/(tp+fn) if tp+fn else 0.,
        pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    for label,mask in [('pollution',high),('clean',~high),('gt115',y>115),('gt150',y>150)]:
        e=error[mask]
        if label!='pollution':result['n_'+label]=int(mask.sum())
        for key,op in [('rmse',lambda v:np.sqrt(np.mean(v**2))),('mae',lambda v:np.mean(abs(v))),('bias',lambda v:np.mean(v))]:
            result[key+'_'+label]=float(op(e)) if len(e) else None
        if label!='clean':
            result['below_fraction_'+label]=float((e<0).mean()) if len(e) else None
            result['above_fraction_'+label]=float((e>0).mean()) if len(e) else None
            result['sign_imbalance_'+label]=abs(float((e<0).mean())-float((e>0).mean())) if len(e) else None
            result['median_error_'+label]=float(np.median(e)) if len(e) else None
    for label,mask in [('all',np.ones(len(y),bool)),('high',high),('clean',~high),('gt115',y>115),('gt150',y>150)]:
        e=error[mask]
        result['n_'+label]=int(mask.sum())
        result['rmse_'+label]=float(np.sqrt(np.mean(e**2))) if len(e) else None
        result['bias_'+label]=float(e.mean()) if len(e) else None
        result['below_fraction_'+label]=float((e<0).mean()) if len(e) else None
    return result


def classify(frame,selected,centers,info):
    x=(frame[selected].to_numpy(float)-np.array(info['feature_minimum']))/np.array(info['feature_span'])
    center=(centers[selected].to_numpy(float)-np.array(info['feature_minimum']))/np.array(info['feature_span'])
    x=x/np.maximum(np.sqrt(np.sum(x*x,axis=1,keepdims=True)),1e-8)
    center=center/np.maximum(np.sqrt(np.sum(center*center,axis=1,keepdims=True)),1e-8)
    kernel=np.exp(-.5*((frame.PM25.to_numpy(float)[:,None]-centers.PM25.to_numpy(float)[None,:])/info['sigma_y'])**2)
    return (kernel*(x@center.T)).argmax(1)


def physical_quality(frame,train,requested):
    raw=frame[FULL].to_numpy(float);y=frame.PM25.to_numpy(float)
    ws=np.hypot(frame.U10.to_numpy(float),frame.V10.to_numpy(float))
    result=dict(n_generated=len(frame),quota_complete=len(frame)==requested,finite=bool(np.isfinite(raw).all()),
        corr_pm_di=float(np.corrcoef(y,frame.DI.to_numpy(float))[0,1]),
        corr_pm_ri_proxy=float(np.corrcoef(y,frame.RI_proxy.to_numpy(float))[0,1]),
        peak_exceedance_rate=float((y>train.PM25.max()).mean()),generated_peak=float(y.max()),
        generated_pm_mean=float(y.mean()),generated_pm_std=float(y.std()),
        identity_WS_max_abs_error=float(np.max(abs(frame.WS.to_numpy(float)-ws))),
        identity_DI_max_abs_error=float(np.max(abs(frame.DI.to_numpy(float)-frame.BLH.to_numpy(float)*ws))),
        identity_RI_max_abs_error=float(np.max(abs(frame.RI_proxy.to_numpy(float)-(frame.NO2.to_numpy(float)+frame.MDA8.to_numpy(float))))),
        class_mismatch_rate=float((frame.requested_cluster!=frame.assigned_cluster).mean()),
        upper_saturation_rate=float((y>=train.PM25.max()*.999).mean()))
    domain=bool((frame[['PM25','MDA8','NO2','BLH','SLP','SSR','T2m','TP']].to_numpy(float)>=0).all()
        and frame.RH.between(0,100).all() and frame.TCC.between(0,1).all())
    result['domain_passed']=domain
    result['passed']=bool(result['quota_complete'] and result['finite'] and domain and result['corr_pm_di']<=0
        and result['corr_pm_ri_proxy']>=0 and result['peak_exceedance_rate']==0 and result['class_mismatch_rate']==0
        and result['identity_WS_max_abs_error']<=1e-4 and result['identity_DI_max_abs_error']<=.02
        and result['identity_RI_max_abs_error']<=.001 and result['generated_pm_std']>1e-6)
    return result


def generated(data,fold,seed,arm,end):
    if arm=='real_only':return None
    folder=OLD/f'fold_{fold}'
    if arm=='bootstrap':
        inventory=csv(folder/'eligible_training_clusters.csv')
        quotas=np.asarray(read(folder/'quota_capped_inverse.json')['quotas'],int)
        rng=np.random.default_rng(seed+811)
        sampled=np.concatenate([rng.choice(np.flatnonzero(inventory.cluster.to_numpy()==c),size=q,replace=True)
            for c,q in enumerate(quotas) if q])
        ids=inventory.endpoint_id.to_numpy(int)[sampled]
        frame=data.iloc[ids][FULL+HISTORY+['BLH_lag1']].copy().reset_index(drop=True)
        frame['context_id']=ids
        frame['requested_cluster']=inventory.cluster.to_numpy(int)[sampled]
    else:
        assert arm=='parent_epoch100'
        frame=csv(folder/f'seed_{seed}/class_and_moments/final/synthetic.csv')
        frame[FULL]=frame[FULL].astype(np.float32)
        ids=frame.context_id.to_numpy(int)
        for name in HISTORY+['BLH_lag1']:
            frame[name]=data.iloc[ids][name].to_numpy(float)
    assert ids.min()>=7 and data.date.iloc[ids].le(end).all()
    assert (data.date.iloc[ids].to_numpy()-data.date.iloc[ids-1].to_numpy()==np.timedelta64(1,'D')).all()
    same(frame.BLH_lag1,data.BLH.iloc[ids-1].to_numpy(float),0.)
    return frame


def training_arrays(real,extra,bounds):
    x27,x29,_=independent_features(real,bounds)
    y=real.PM25.to_numpy(float)
    ng=0 if extra is None else len(extra)
    if extra is not None:
        g27,g29,_=independent_features(extra,bounds)
        x27=np.r_[x27,g27];x29=np.r_[x29,g29];y=np.r_[y,extra.PM25.to_numpy(float)]
    raw=np.where(real.PM25.to_numpy(float)>75,8.,1.)
    weights=np.r_[raw/raw.mean(),np.full(ng,.25)]
    same(weights[:len(real)].sum(),len(real))
    return x27,x29,y,weights


def boundary_check(path,prefix):
    stored=read(path)
    simple=independent_bounds(prefix)
    expected=dict(height_floor=simple['h_floor'],ratio_min=simple['r_min'],ratio_max=simple['r_max'],
        training_start=str(prefix.date.iloc[0].date()),training_end=str(prefix.date.iloc[-1].date()),
        real_prefix_days=len(prefix),continuous_pair_count=len(prefix)-1,
        first_seven_context_days_included=True,only_real_prefix_used=True)
    check_numbers(expected,stored,0.)
    assert set(stored)==set(expected)
    return simple,stored


def independent_details(frame,bounds):
    raw,derived,trace=independent_features(frame,bounds)
    current,previous=trace['height_raw'],trace['previous_height_raw']
    raw_ratio=np.divide(previous,current,out=np.full(len(raw),np.nan),where=current>0)
    details=dict(current_BLH_raw=current,BLH_lag1=previous,
        current_height_floor_applied=trace['current_height_floored'],
        previous_height_floor_applied=trace['previous_height_floored'],
        raw_height_ratio=raw_ratio,raw_height_ratio_defined=current>0,
        safe_height_ratio=trace['safe_height_ratio_raw'],mixing_ratio=trace['height_ratio'],
        ratio_clip_low=trace['ratio_clipped_low'],ratio_clip_high=trace['ratio_clipped_high'],
        log_H_ratio=trace['log_H_ratio'],PM_dilution_proxy=trace['PM_dilution_proxy'])
    return raw,derived,details


def same_nan(left,right,tol=1e-10):
    left,right=np.asarray(left),np.asarray(right)
    same(np.isnan(left),np.isnan(right),0.)
    return same(left[~np.isnan(left)],right[~np.isnan(right)],tol)


def input_summary(details):
    return dict(n=len(details['mixing_ratio']),current_floor_count=int(details['current_height_floor_applied'].sum()),
        previous_floor_count=int(details['previous_height_floor_applied'].sum()),
        raw_ratio_undefined_count=int((~details['raw_height_ratio_defined']).sum()),
        ratio_clip_low_count=int(details['ratio_clip_low'].sum()),ratio_clip_high_count=int(details['ratio_clip_high'].sum()),
        proxy_min=float(details['PM_dilution_proxy'].min()),proxy_max=float(details['PM_dilution_proxy'].max()))


def check_input_file(path,expected,data,bounds,is_generated=False):
    stored=csv(path)
    assert len(stored)==len(expected)
    for name in FULL+HISTORY:
        if is_generated and name in FULL:
            same(stored[name].astype(np.float32),expected[name].astype(np.float32),0.)
        else:
            same(stored[name],expected[name],0.)
    ids=stored.context_id.to_numpy(int)
    assert (ids>=7).all() and ids.max()<len(data)
    if 'context_id' in expected:
        same(ids,expected.context_id.to_numpy(int),0.)
    else:
        same(ids,expected.index.to_numpy(int),0.)
    same(stored.context_date.to_numpy(),data.date.iloc[ids].dt.strftime('%Y-%m-%d').to_numpy(),0.)
    raw,derived,details=independent_details(expected,bounds)
    for name,values in details.items():
        if name=='raw_height_ratio':same_nan(stored[name],values,0.)
        else:same(stored[name],values,0.)
    same(stored[TAIL_NAMES],derived,0.) if not is_generated else same(stored[TAIL_NAMES].assign(**{
        name:stored[name].astype(np.float32).astype(float) for name in NAMES if name in FULL}),derived,0.)
    # Height safety affects derived inputs only; old full fields stay intact.
    return details


def check_fitted_tail(folder,tail,raw,x,y,w,seed,cutoff,old,boundaries):
    record=read(folder/'fit_audit.json')
    assert record['fit_seed']==seed and record['train_end']==cutoff and record['actual_new_HGB_fits']==1
    assert record['x_shape']==list(x.shape) and record['x_dtype']==str(x.dtype)
    assert record['feature_names']==TAIL_NAMES and record['raw_input_names']==INPUT_NAMES
    assert record['boundaries']==boundaries
    for name,values in [('x',x),('raw_input',raw),('y',y),('sample_weight',w)]:
        assert record[name+'_sha256']==array_sha(values),(folder,name)
    assert type(tail) is HistGradientBoostingRegressor
    params=tail.get_params(deep=False)
    old_params=old.tail.get_params(deep=False)
    assert params==old_params,(folder,params,old_params)
    assert params['random_state']==seed and params['max_iter']==200 and params['learning_rate']==.05
    assert params['max_leaf_nodes']==15 and params['min_samples_leaf']==20 and params['l2_regularization']==1.
    assert params['early_stopping'] is False and params['loss']=='squared_error'
    for key,value in record['parameters'].items():assert params[key]==value,(folder,key)
    assert tail.n_features_in_==29 and tail.n_iter_==200
    fitted=load(folder/'tail.joblib')
    assert semantic_hash(fitted)==semantic_hash(tail)
    initial_error=same(tail._baseline_prediction.ravel()[0],np.average(y,weights=w),1e-10)
    threshold_error=0.
    for column,stored in zip(x.T,tail._bin_mapper.bin_thresholds_):
        column=np.sort(column)
        distinct=np.unique(column).astype(np.float64)
        if len(distinct)<=params['max_bins']:
            expected=(distinct[:-1]+distinct[1:])*.5
        else:
            percentiles=np.linspace(0,100,num=params['max_bins']+1)[1:-1]
            expected=np.percentile(column,percentiles,method='midpoint').astype(np.float64)
        threshold_error=max(threshold_error,same(stored,expected,0.))
    # Unchanged first26 feature values preserve their original bin boundaries.
    for original,current in zip(old.tail._bin_mapper.bin_thresholds_,tail._bin_mapper.bin_thresholds_[:26]):
        same(original,current,0.)
    return dict(training_rows=len(y),training_features=29,exact_X_raw_y_weight_hashes=True,
        initial_weighted_mean_max_error=initial_error,all29_NumPy_binning_max_error=threshold_error,
        first26_bin_thresholds_unchanged=True,old_HGB_parameters_unchanged=True)


def check_prediction(folder,frame,bounds,boundaries,old,objective):
    blob=load(folder/'predictor.joblib');model=blob['model']
    assert model.feature_names==blob['feature_names']==INPUT_NAMES
    assert model.tail_feature_names==blob['tail_feature_names']==TAIL_NAMES
    assert model.base_feature_names==NAMES and model.boundaries==boundaries and model.mode==objective
    assert model.spec==old.spec and semantic_hash(model.original)==semantic_hash(old)
    raw,derived,details=independent_details(frame,bounds)
    x=raw[:,:26]
    base=old.base.predict(x)
    old_tail=old.tail.predict(x)
    if old.spec['mode']=='gate':
        gate=old.gate.predict_proba(x)[:,1]
        fraction=gate**old.spec['power']
    else:
        assert old.spec['mode']=='blend'
        gate=np.zeros(len(x));fraction=np.full(len(x),old.spec['alpha'])
    original=base+fraction*(old_tail-base)
    if objective=='original_hgb':
        assert model.tail is None
        raw_tail=tail=old_tail;pred=original
    elif objective=='mixing_hgb':
        raw_tail=model.tail.predict(derived);tail=np.maximum(0.,raw_tail)
        pred=base+fraction*(tail-base)
    else:
        assert objective in ['proxy_routed','proxy_unrouted'] and model.tail is None
        raw_tail=tail=details['PM_dilution_proxy']
        pred=base+fraction*(tail-base) if objective=='proxy_routed' else tail.copy()
    details.update(predicted_pm25=pred,original_prediction=original,base_prediction=base,
        tail_prediction=tail,raw_tail_prediction=raw_tail,
        tail_floor_applied=(raw_tail<0) if objective=='mixing_hgb' else np.zeros(len(raw_tail),bool),
        gate_probability=gate,mixing_fraction=fraction)
    assert np.isfinite(pred).all() and (pred>=0).all()
    before=semantic_hash(model)
    actual=model.predict_details(raw)
    assert set(actual)==set(details)
    maximum=0.
    for name,expected in details.items():
        check=same_nan if name=='raw_height_ratio' else same
        maximum=max(maximum,check(actual[name],expected,0.))
    maximum=max(maximum,same(model.predict(raw),pred,0.))
    assert semantic_hash(model)==before
    stored=csv(folder/'predictions.csv')
    same(stored.date.to_numpy(),frame.date.dt.strftime('%Y-%m-%d').to_numpy(),0.)
    same(stored.observed_pm25,frame.PM25.to_numpy(float),0.)
    for name,values in details.items():
        maximum=max(maximum,(same_nan if name=='raw_height_ratio' else same)(stored[name],values,0.))
    policy=read(folder/'policy.json')
    assert policy['mode']==objective and policy['raw_input_names']==INPUT_NAMES and policy['tail_feature_names']==TAIL_NAMES
    assert policy['uses_frozen_route']==(objective!='proxy_unrouted') and policy['pure_proxies_are_diagnostics_not_selectable']
    return model,metrics(frame.PM25.to_numpy(float),pred),maximum,pred,details


def run():
    assert (OUT/'experiment_complete.json').exists(),'Wait until the runner completes.'
    done=read(OUT/'experiment_complete.json')
    protocol=read(OUT/'protocol_before_fitting.json')
    frozen=read(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_regressor_fits']==25
    assert done['new_inner_tail_fits']==4 and done['new_outer_tail_fits']==21
    assert done['new_GAN_fits']==done['new_gate_fits']==0
    assert done['boundary_metadata_computations']==7 and done['outer_prediction_rows']==135
    assert done['outer_bin_rows']==675 and done['phase_rows']==810 and done['inner_metric_rows']==20
    assert done['no_test_scoring'] and done['only_training_inner_selection'] and not done['old_incumbents_replaced']
    assert protocol['candidate']=='mixing_hgb' and protocol['selectable']==['mixing_hgb']
    assert protocol['raw_input_names']==INPUT_NAMES and protocol['base_gate_names']==NAMES and protocol['tail_names']==TAIL_NAMES
    assert protocol['fixed_controls']==['original_hgb','proxy_routed','proxy_unrouted']
    assert protocol['expected_fits']==dict(inner_HGB=4,outer_HGB=21,total_HGB=25,new_GAN=0,new_gate=0,boundary_computations=7)
    assert protocol['arms']==['real_only','bootstrap','parent_epoch100'] and protocol['seeds']==[42,2026,3407]
    assert protocol['new_tail_nonnegative_floor'] and protocol['no_upper_output_clamp'] and protocol['synthetic_weight']==.25
    assert protocol['no_outer_selection'] and protocol['no_test_scoring'] and not protocol['old_incumbents_replaced']
    assert protocol['real_only_display_slots_share_one_actual_seed42_model'] and protocol['existing_validation_is_exploratory']
    expected_folds={'main':['2022-02-28','2023-08-31',[2020,2021]],
        'historical_2020':['2020-02-29','2021-02-28',[2018,2019]],
        'historical_2021':['2021-02-28','2022-02-28',[2019,2020]]}
    assert protocol['folds']==expected_folds
    guards=protocol['guards']
    assert guards['max_high_ratio']==1.05 and guards['mean_high_ratio']==.98
    assert guards['max_all_ratio']==1.05 and guards['max_clean_ratio']==1.10
    assert guards['mean_absolute_bias_ratio']==.95 and guards['near_zero_abs_bias_threshold']==1.
    assert frozen['no_outer_data_used'] and frozen['only_mixing_hgb_selectable']
    assert frozen['protocol_sha256']==sha(OUT/'protocol_before_fitting.json')
    assert frozen['inner_metrics_sha256']==sha(OUT/'inner_metrics.csv')
    source_before=read(OUT/'source_integrity_before.json')
    source_after=read(OUT/'source_integrity_after.json')
    assert source_after['unchanged']
    for path,digest in source_before.items():assert source_after['source_sha256'][path]==digest
    for path,digest in source_after['source_sha256'].items():assert sha(path)==digest,path
    for path in (OUT/'code_snapshot').iterdir():
        assert sha(path)==sha(ROOT/path.name)==source_before[str((ROOT/path.name).resolve())]
    old_selection=read(HIGH/'inner_selection_frozen.json')['decisions']
    specs={fold:value['environment_history_26']['guarded']['spec'] for fold,value in old_selection.items()}
    assert protocol['frozen_specs']==specs
    fits=csv(OUT/'fit_counts.csv')
    assert len(fits)==25 and fits.actual_new_HGB_fits.eq(1).all()
    assert (fits.stage=='inner').sum()==4 and (fits.stage=='outer').sum()==21
    assert fits.key.is_unique and fits.seconds.ge(0).all()
    computations=read(OUT/'boundary_metadata_computations.json')
    assert len(computations)==7 and len({row['cutoff'] for row in computations})==5
    assert len({row['key'] for row in computations})==7
    inner=csv(OUT/'inner_metrics.csv')
    pairings=read(OUT/'inner_pairing_audits.json')
    summaries=read(OUT/'inner_candidate_summaries.json')
    assert len(inner)==20 and len(pairings)==5 and len(summaries)==3
    needed={}
    for fold,(_,_,years) in protocol['folds'].items():
        for year in years:needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    assert sorted(needed)==[2018,2019,2020,2021]
    data=load_data('2022-02-28')
    inner_map={};inner_checks=[];boundary_checks=[];input_checks=[]
    prediction_error=metric_error=bin_error=phase_error=0.
    total_tail_floor_events=0
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff=str((start-pd.Timedelta(days=1)).date())
        prefix=data.loc[data.date.le(cutoff)]
        bounds,boundaries=boundary_check(OUT/'boundary_metadata'/f'inner_year_{year}'/'boundaries.json',prefix)
        record=next(row for row in computations if row['key']==f'inner_year_{year}')
        assert record['prefix_height_sha256']==array_sha(prefix.BLH.to_numpy(float)) and record['cutoff']==cutoff
        check_numbers(boundaries,record,0.)
        boundary_checks.append(dict(stage='inner',year=year,**boundaries))
        real=data.iloc[7:].loc[data.iloc[7:].date.lt(start)].copy()
        validation=data.loc[data.date.between(start,end)].copy()
        assert real.date.max()<validation.date.min()
        folder=OUT/'inner'/f'year_{year}'
        real_d=check_input_file(folder/'real_training_inputs.csv',real,data,bounds)
        val_d=check_input_file(folder/'validation_inputs.csv',validation,data,bounds)
        diag=read(folder/'input_diagnostics.json')
        check_numbers(input_summary(real_d),diag['real'],0.)
        check_numbers(input_summary(val_d),diag['validation'],0.)
        input_checks.append(dict(stage='inner',year=year,real=diag['real'],validation=diag['validation']))
        raw,x,y,w=training_arrays(real,None,bounds)
        first_old=None;state=None
        for sid,spec in routes.items():
            source=QOUT/'inner'/f'year_{year}'/sid/'squared_error'
            old=load(source/'predictor.joblib')['model']
            assert old.feature_names==NAMES and old.spec==spec
            pairing=next(row for row in pairings if row['year']==year and row['spec_id']==sid)
            assert Path(pairing['source_model'])==source/'predictor.joblib'
            assert pairing['boundaries']==boundaries and pairing['route_reuses_same_year_fitted_tail']
            assert pairing['x_sha256']==array_sha(x) and pairing['y_sha256']==array_sha(y) and pairing['weights_sha256']==array_sha(w)
            if first_old is None:first_old=old
            else:
                assert semantic_hash(first_old.base)==semantic_hash(old.base)
                assert semantic_hash(first_old.tail)==semantic_hash(old.tail)
            for objective in OBJECTIVES[:-1]:
                model,metric,error,p,details=check_prediction(folder/sid/objective,validation,bounds,boundaries,old,objective)
                prediction_error=max(prediction_error,error)
                row=inner.loc[inner.year.eq(year)&inner.spec_id.eq(sid)&inner.candidate.eq(objective)]
                assert len(row)==1
                row=row.iloc[0]
                assert row.n_train==len(real) and row.train_end==cutoff
                metric_error=max(metric_error,check_numbers({k:v for k,v in metric.items() if k in row},row))
                inner_map[(year,sid,objective)]=metric
                if objective=='original_hgb':
                    same(p,csv(source/'predictions.csv').predicted_pm25.to_numpy(float),0.)
                if objective=='mixing_hgb':
                    if state is None:
                        result=check_fitted_tail(folder/'fitted_tail',model.tail,raw,x,y,w,42,cutoff,first_old,boundaries)
                        result.update(stage='inner',year=year)
                        inner_checks.append(result);state=semantic_hash(model.tail)
                        fit_record=read(folder/'fitted_tail/fit_audit.json')
                        assert fit_record['base_hash']==pairing['base_hash'] and fit_record['gate_hash']==pairing['gate_hash']
                    else:assert state==semantic_hash(model.tail)
                    total_tail_floor_events+=int(details['tail_floor_applied'].sum())
    assert len(inner_checks)==4
    decisions=[]
    for fold,(_,_,years) in protocol['folds'].items():
        sid=specs[fold]['id'];outcomes=[]
        for year in years:
            old,new=[inner_map[(year,sid,label)] for label in ['original_hgb','mixing_hgb']]
            ob,nb=abs(old['bias_high']),abs(new['bias_high'])
            outcomes.append(dict(year=year,high_ratio=new['rmse_high']/old['rmse_high'],overall_ratio=new['rmse_all']/old['rmse_all'],
                clean_ratio=new['rmse_clean']/old['rmse_clean'],abs_bias_ratio=nb/ob if ob>=1 else None,
                near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
        mh=float(np.mean([r['high_ratio'] for r in outcomes]));ma=float(np.mean([r['overall_ratio'] for r in outcomes]))
        relative=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]
        mb=float(np.mean(relative)) if relative else 1.
        passed=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98
            and max(r['overall_ratio'] for r in outcomes)<=1.05 and max(r['clean_ratio'] for r in outcomes)<=1.10
            and (mb<=.95 if relative else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
        expected=dict(mean_high_ratio=mh,mean_abs_bias_ratio=mb,mean_overall_ratio=ma,eligible=passed,score=.6*mh+.3*mb+.1*ma)
        saved=next(row for row in summaries if row['fold']==fold)
        assert saved['candidate']=='mixing_hgb' and saved['inner_years']==years
        check_numbers(expected,saved)
        for actual,stored in zip(outcomes,saved['outcomes']):check_numbers(actual,stored)
        selected='mixing_hgb' if passed else 'original_hgb'
        decision=frozen['decisions'][fold]
        assert decision['selected_candidate']==selected and decision['fallback']==(not passed)
        assert decision['spec']==specs[fold] and decision['inner_years']==years and decision['comparison']==saved
        decisions.append(dict(fold=fold,selected=selected,outcomes=outcomes,**expected))
    # Outer metrics are deliberately opened only after independent reconstruction
    # of all real-prefix decisions and their frozen selection record.
    data=load_data('2023-08-31')
    outer=csv(OUT/'validation_metrics.csv');bins=csv(OUT/'concentration_bin_metrics.csv')
    phases=csv(OUT/'phase_metrics.csv');pairings=read(OUT/'outer_pairing_audits.json')
    assert len(outer)==135 and len(bins)==675 and len(phases)==810 and len(pairings)==27
    mapping=dict(real_only='real_only',bootstrap='bootstrap',parent_epoch100='original_direction')
    actual_fits=aliases=0;outer_checks=[];model_checks=[];quality_checks=[]
    for fold,(end,val_end,_) in protocol['folds'].items():
        prefix=data.loc[data.date.le(end)]
        bounds,boundaries=boundary_check(OUT/'boundary_metadata'/f'outer_{fold}'/'boundaries.json',prefix)
        record=next(row for row in computations if row['key']==f'outer_{fold}')
        assert record['prefix_height_sha256']==array_sha(prefix.BLH.to_numpy(float)) and record['cutoff']==end
        check_numbers(boundaries,record,0.)
        boundary_checks.append(dict(stage='outer',fold=fold,**boundaries))
        inventory=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv')
        real=data.iloc[inventory.endpoint_id.to_numpy(int)].copy()
        validation=data.loc[data.date.gt(end)&data.date.le(val_end)].copy()
        assert real.date.max()<=pd.Timestamp(end)<validation.date.min()
        yv=validation.PM25.to_numpy(float)
        folder=OUT/f'fold_{fold}'
        rd=check_input_file(folder/'real_training_inputs.csv',real,data,bounds)
        vd=check_input_file(folder/'validation_inputs.csv',validation,data,bounds)
        diag=read(folder/'input_diagnostics.json')
        check_numbers(input_summary(rd),diag['real'],0.);check_numbers(input_summary(vd),diag['validation'],0.)
        input_checks.append(dict(stage='outer',fold=fold,real=diag['real'],validation=diag['validation']))
        real_state=None;selected=frozen['decisions'][fold]['selected_candidate']
        quota=read(OLD/f'fold_{fold}/quota_capped_inverse.json')
        prep=read(OLD/f'fold_{fold}/fold_preprocessing.json')
        centers=csv(OLD/f'fold_{fold}/cluster_centers.csv')
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                dest=folder/f'seed_{seed}'/arm
                reference=HIGH/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/mapping[arm]/'guarded'
                old=load(reference/'predictor.joblib')['model']
                assert old.spec==specs[fold] and old.feature_names==NAMES
                extra=generated(data,fold,seed,arm,end)
                ng=0 if extra is None else len(extra)
                raw,x,y,w=training_arrays(real,extra,bounds)
                if extra is not None:
                    gd=check_input_file(dest/'generated_training.csv',extra,data,bounds,is_generated=arm=='parent_epoch100')
                    check_numbers(input_summary(gd),read(dest/'generated_input_diagnostics.json'),0.)
                    input_checks.append(dict(stage='generated',fold=fold,seed=seed,arm=arm,**input_summary(gd)))
                    if arm=='parent_epoch100':
                        quality=physical_quality(extra,prefix,quota['total'])
                        check_numbers(quality,read(dest/'generator_quality.json'))
                        assert quality['passed']
                        assigned=classify(extra,prep['selection']['selected'],centers,prep['clustering'])
                        same(assigned,extra.assigned_cluster.to_numpy(int),0.)
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']),0.)
                        assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                        quality_checks.append(dict(fold=fold,seed=seed,AP_assignments_exact=True,quotas_exact=True,**quality))
                row_pair=next(row for row in pairings if row['fold']==fold and row['seed']==seed and row['arm']==arm)
                reused=arm=='real_only' and seed!=42
                fit_seed=int(old.tail.random_state)
                assert row_pair['actual_new_fit']==(not reused) and row_pair['cache_reused']==reused
                assert row_pair['fit_seed']==fit_seed and row_pair['boundaries']==boundaries
                assert Path(row_pair['source_model'])==reference/'predictor.joblib'
                for name,values in [('x',x),('raw_input',raw),('y',y),('sample_weight',w)]:
                    assert row_pair[name+'_sha256']==array_sha(values),(fold,seed,arm,name)
                check_numbers(dict(n_real=len(real),n_generated=ng,real_weight_sum=float(w[:len(real)].sum()),synthetic_weight_sum=.25*ng),row_pair)
                predictions={};tail=None
                for objective in OBJECTIVES:
                    mode=selected if objective=='training_selected' else objective
                    model,metric,error,p,details=check_prediction(dest/objective,validation,bounds,boundaries,old,mode)
                    predictions[objective]=p
                    prediction_error=max(prediction_error,error)
                    stored=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(stored)==1
                    stored=stored.iloc[0]
                    assert stored.selected_candidate==selected and stored.n_real==len(real) and stored.n_generated==ng
                    metric_error=max(metric_error,check_numbers({k:v for k,v in metric.items() if k in stored},stored))
                    peak=int(np.argmax(yv));maximum=int(np.argmax(p))
                    assert stored.peak_date==str(validation.date.iloc[peak].date())
                    assert stored.maximum_prediction_date==str(validation.date.iloc[maximum].date())
                    check_numbers(dict(peak_observed=yv[peak],peak_prediction=p[peak],maximum_prediction=p[maximum],observed_at_maximum_prediction=yv[maximum]),stored,0.)
                    if objective=='original_hgb':
                        same(p,csv(reference/'predictions.csv').predicted_pm25.to_numpy(float),0.)
                    if objective=='mixing_hgb':
                        tail=model.tail;total_tail_floor_events+=int(details['tail_floor_applied'].sum())
                    br=bins.loc[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)]
                    assert len(br)==5
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(yv>lo)&(yv<=hi);e=p[mask]-yv[mask]
                        expected=dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,bias=float(e.mean()) if len(e) else None)
                        value=br.loc[br.bin_index.eq(index)];assert len(value)==1
                        bin_error=max(bin_error,check_numbers(expected,value.iloc[0]))
                    pr=phases.loc[phases.fold.eq(fold)&phases.seed.eq(seed)&phases.arm.eq(arm)&phases.objective.eq(objective)]
                    assert len(pr)==6
                    change=yv-validation.PM25_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(yv),bool)),('high',yv>75)]:
                            mask=pmask&bmask;e=p[mask]-yv[mask]
                            expected=dict(n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else None,
                                bias=float(e.mean()) if len(e) else None,mae=float(np.mean(abs(e))) if len(e) else None)
                            value=pr.loc[pr.phase.eq(phase)&pr.band.eq(band)];assert len(value)==1
                            phase_error=max(phase_error,check_numbers(expected,value.iloc[0]))
                    model_checks.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,
                        original_model_preserved=True,formula_and_reload_exact=True,base_gate_fraction_original26_exact=True))
                assert tail is not None
                if reused:
                    assert not (dest/'fitted_tail/fit_audit.json').exists()
                    assert real_state==semantic_hash(tail);aliases+=1
                else:
                    result=check_fitted_tail(dest/'fitted_tail',tail,raw,x,y,w,fit_seed,end,old,boundaries)
                    fit_record=read(dest/'fitted_tail/fit_audit.json')
                    assert fit_record['base_hash']==row_pair['base_hash'] and fit_record['gate_hash']==row_pair['gate_hash']
                    result.update(stage='outer',fold=fold,seed=seed,arm=arm)
                    outer_checks.append(result);actual_fits+=1
                    if arm=='real_only':real_state=semantic_hash(tail)
                same(predictions['training_selected'],predictions[selected],0.)
                assert sha(dest/'training_selected/predictor.joblib')==sha(dest/selected/'predictor.joblib')
    assert actual_fits==21 and aliases==6 and len(outer_checks)==21 and len(quality_checks)==9
    assert len(list(OUT.glob('inner/year_*/fitted_tail/fit_audit.json')))==4
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_tail/fit_audit.json')))==21
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==135
    events=[json.loads(line) for line in tracked(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[row for row in events if row['event']=='tail_fitted']
    assert len(fitted)==25 and [row['cumulative_fits'] for row in fitted]==list(range(1,26))
    selected_index=next(i for i,row in enumerate(events) if row['event']=='selection_frozen')
    assert all(i>selected_index for i,row in enumerate(events) if row.get('stage')=='outer' or row['event']=='outer_arm_complete')
    assert events[-1]['event']=='experiment_complete'
    assert len(boundary_checks)==7
    # This script never fits estimators or invokes the runner's feature/metric/
    # boundary/selection functions. All checks above are reloads and arithmetic.
    for path,digest in source_after['source_sha256'].items():assert sha(path)==digest,path
    result=dict(verified=True,status='passed',new_model_fits_by_audit=0,
        actual_inner_tail_fits=4,actual_outer_tail_fits=21,total_new_tail_fits=25,new_GAN_fits=0,new_gate_fits=0,
        inner_metric_rows=20,outer_prediction_rows=135,outer_bin_rows=675,outer_phase_rows=810,
        boundary_metadata_computations=7,unique_real_prefix_cutoffs=5,
        real_only_reused_slots=aliases,unique_real_only_tail_fits=3,
        saved_prediction_max_abs_difference=prediction_error,metric_max_abs_difference=metric_error,
        bin_max_abs_difference=bin_error,phase_max_abs_difference=phase_error,
        original26_base_gate_and_fraction_exact=True,all29_HGB_bin_thresholds_independently_verified=True,
        exact_training27_derived29_y_weight_hashes_verified=True,
        all_selection_decisions_reconstructed_before_outer_scores=True,decisions=decisions,
        bounds_use_complete_real_prefix_only=True,first7_context_days_included=True,
        real_weights_only_normalized=True,synthetic_per_row_weight=.25,
        old_GAN_rows_unchanged_float32=True,old_GAN_AP_assignments_and_quotas_verified=True,
        all9_old_GAN_qualifications_passed=True,pure_proxies_not_selectable=True,
        tail_nonnegative_floor_events=total_tail_floor_events,no_upper_prediction_clipping=True,
        no_old_test_target_parse_after_20230831=True,no_old_test_scoring=True,no_incumbent_replacement=True,
        existing_outer_validation_is_exploratory=True,old_sources_and_code_snapshots_unchanged=True,
        inner_fit_checks=inner_checks,outer_fit_checks=outer_checks,boundary_checks=boundary_checks,
        input_diagnostic_checks=input_checks,GAN_quality_checks=quality_checks,outer_model_checks=model_checks,
        sources_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:value for key,value in result.items() if key not in [
        'inner_fit_checks','outer_fit_checks','boundary_checks','input_diagnostic_checks','GAN_quality_checks','outer_model_checks','sources_sha256']},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    try:
        with threadpool_limits(4):
            run()
    except Exception:
        if OUT.exists():
            (OUT/'integrity_audit_failed.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
