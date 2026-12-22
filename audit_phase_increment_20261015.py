"""Independent zero-fit audit of the fixed delta/phase increment experiment.

The new runner is never imported. Real history, generated contexts, all target
and branch arrays, model equations, diagnostics, and training-only selection
are reconstructed independently. Estimators are reloaded but never fitted.
"""
from pathlib import Path
import ast
import hashlib
import json
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/phase_increment_20261015'
OLD = ROOT/'outputs/class_consistency_20261013'
HIGH = ROOT/'outputs/high_concentration_optimization_20261014'
QOUT = ROOT/'outputs/quantile_tail_optimization_20261014'
SOURCE = ROOT/'data/supplied_data.csv'
PRIMITIVES = ['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
FULL = PRIMITIVES+['WS','DI','RI_proxy']
HISTORY = ['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
NAMES = FULL[1:]+HISTORY
LAG = NAMES.index('PM25_lag1')
CANDIDATES = ['delta_hgb','phase_increment']
FIXED = ['original_hgb',*CANDIDATES]
OBJECTIVES = [*FIXED,'training_selected']
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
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
    # Full-file access reads date inventory only; numeric target values stop at
    # the explicitly required prefix, excluding the old held-out test period.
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
    return frame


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


def independent_frame(frame,data,ids):
    ids=np.asarray(ids)
    assert np.issubdtype(ids.dtype,np.integer) and len(ids)==len(frame)
    assert ids.min()>=7 and ids.max()<len(data)
    assert (data.date.iloc[ids].to_numpy()-data.date.iloc[ids-1].to_numpy()==np.timedelta64(1,'D')).all()
    frame=frame.copy().reset_index(drop=True)
    for name in HISTORY:same(frame[name],data.iloc[ids][name].to_numpy(float),0.)
    frame['context_id']=ids
    frame['context_date']=data.date.iloc[ids].dt.strftime('%Y-%m-%d').to_numpy()
    assert np.isfinite(frame[NAMES+['PM25']].to_numpy(float)).all()
    assert (frame[['PM25','PM25_lag1']].to_numpy(float)>=0).all()
    return frame


def check_input_file(path,expected,data,is_generated=False):
    stored=csv(path)
    assert len(stored)==len(expected)
    for name in FULL+HISTORY:
        if is_generated and name in FULL:same(stored[name].astype(np.float32),expected[name].astype(np.float32),0.)
        else:same(stored[name],expected[name],0.)
    ids=stored.context_id.to_numpy(int)
    same(ids,expected.context_id.to_numpy(int),0.)
    same(stored.context_date.to_numpy(),data.date.iloc[ids].dt.strftime('%Y-%m-%d').to_numpy(),0.)
    if 'requested_cluster' in expected:same(stored.requested_cluster,expected.requested_cluster,0.)
    if 'assigned_cluster' in expected:same(stored.assigned_cluster,expected.assigned_cluster,0.)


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
        frame=data.iloc[ids][FULL+HISTORY].copy().reset_index(drop=True)
        frame['requested_cluster']=inventory.cluster.to_numpy(int)[sampled]
    else:
        assert arm=='parent_epoch100'
        frame=csv(folder/f'seed_{seed}/class_and_moments/final/synthetic.csv')
        assert np.isfinite(frame.context_id).all() and np.equal(frame.context_id,np.floor(frame.context_id)).all()
        frame[FULL]=frame[FULL].astype(np.float32)
        ids=frame.context_id.to_numpy(int)
        for name in HISTORY:frame[name]=data.iloc[ids][name].to_numpy(float)
    assert data.date.iloc[ids].le(end).all()
    return independent_frame(frame,data,ids)


def training_arrays(real,extra):
    frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    delta=y-x[:,LAG];rise=delta>0
    raw=np.where(real.PM25.to_numpy(float)>75,8.,1.)
    w=np.r_[raw/raw.mean(),np.full(0 if extra is None else len(extra),.25)]
    same(w[:len(real)].sum(),len(real))
    return frame,x,y,delta,rise,w


def check_bins(model,x):
    maximum=0.
    assert len(model._bin_mapper.bin_thresholds_)==26
    for column,stored in zip(x.T,model._bin_mapper.bin_thresholds_):
        column=np.sort(column);distinct=np.unique(column).astype(np.float64)
        if len(distinct)<=model.max_bins:expected=(distinct[:-1]+distinct[1:])*.5
        else:expected=np.percentile(column,np.linspace(0,100,num=model.max_bins+1)[1:-1],method='midpoint').astype(np.float64)
        maximum=max(maximum,same(stored,expected,0.))
    return maximum


def check_first_five_newton_steps(model,x,target,weight,kind):
    """Verify stored leaf values against unchanged absolute subset weights.

    These are direct Newton leaf equations, not new training. Float32 gradient
    and Hessian storage matches HGB's documented internal numeric precision.
    """
    raw=np.full(len(target),float(model._baseline_prediction.ravel()[0]))
    maximum=0.;leaves=0
    for trees in model._predictors[:5]:
        assert len(trees)==1
        nodes=trees[0].nodes
        if kind=='classifier':
            probability=1/(1+np.exp(-raw))
            gradient=((probability-target)*weight).astype(np.float32)
            hessian=(probability*(1-probability)*weight).astype(np.float32)
        else:
            gradient=((raw-target)*weight).astype(np.float32)
            hessian=weight.astype(np.float32)
        tree_prediction=np.empty(len(target));stack=[(0,np.arange(len(target)))]
        while stack:
            index,ids=stack.pop();node=nodes[index]
            assert int(node['count'])==len(ids)
            assert node['is_categorical']==0
            if node['is_leaf']:
                expected=-model.learning_rate*gradient[ids].sum(dtype=np.float64)/(hessian[ids].sum(dtype=np.float64)+model.l2_regularization)
                actual=float(node['value']);difference=abs(actual-expected)
                assert difference<=2e-6*max(1.,abs(expected)),(kind,index,difference,expected,actual)
                maximum=max(maximum,difference);leaves+=1
                tree_prediction[ids]=actual
            else:
                mask=x[ids,int(node['feature_idx'])]<=node['num_threshold']
                stack.extend([(int(node['left']),ids[mask]),(int(node['right']),ids[~mask])])
        raw+=tree_prediction
    return maximum,leaves


def check_bundle(folder,tails,frame,x,y,delta,rise,w,seed,cutoff,old,stage,key,protocol):
    audit=read(folder/'training_audit.json')
    assert audit['stage']==stage and audit['key']==key and audit['fit_seed']==seed and audit['train_end']==cutoff
    assert audit['feature_names']==NAMES and audit['experts_keep_original_subset_weights_without_renormalizing']
    check_numbers(dict(n_train=len(y),n_rise=int(rise.sum()),n_nonrise=int((~rise).sum()),n_unchanged=int((delta==0).sum())),audit,0.)
    for name,values in [('x',x),('y',y),('delta',delta),('phase',rise.astype(int)),('sample_weight',w),('context_id',frame.context_id.to_numpy(int))]:
        assert audit[name+'_sha256']==array_sha(values),(folder,name)
    assert frame.context_date.le(cutoff).all()
    assert audit['original_base_hash']==joblib.hash(old.base) and audit['original_gate_hash']==joblib.hash(old.gate)
    stored=load(folder/'tails.joblib')
    assert semantic_hash(stored)==semantic_hash(tails)
    assert tails['delta_hgb'].lag_index==tails['phase_increment'].lag_index==LAG
    parts=[('delta',np.ones(len(y),bool),delta,'regressor',tails['delta_hgb'].learner),
        ('phase_classifier',np.ones(len(y),bool),rise.astype(int),'classifier',tails['phase_increment'].classifier),
        ('rise_magnitude',rise,delta,'regressor',tails['phase_increment'].rise),
        ('nonrise_magnitude',~rise,-delta,'regressor',tails['phase_increment'].nonrise)]
    rows=[]
    for name,mask,target,kind,model in parts:
        xx,yy,ww=x[mask],target[mask],w[mask]
        record=read(folder/f'{name}_fit_audit.json')
        assert record['member']==name and record['kind']==kind and record['n']==int(mask.sum())
        for label,values in [('x',xx),('target',yy),('weights',ww),('mask',mask)]:
            assert record[label+'_sha256']==array_sha(values),(folder,name,label)
        same(record['weight_sum'],ww.sum(),0.)
        assert type(model) is (HistGradientBoostingClassifier if kind=='classifier' else HistGradientBoostingRegressor)
        params=model.get_params(deep=False)
        expected=dict(protocol['classifier_parameters'] if kind=='classifier' else protocol['regressor_parameters'],random_state=seed)
        assert record['parameters']==expected
        for label,value in expected.items():assert params[label]==value,(name,label,params[label],value)
        assert model.n_features_in_==26 and model.n_iter_==200 and len(model._predictors)==200
        assert model.do_early_stopping_ is False and params['warm_start'] is False
        if kind=='classifier':
            assert params['class_weight'] is None and params['loss']=='log_loss'
            same(model.classes_,[0,1],0.)
            prior=np.average(yy,weights=ww);baseline=np.log(prior/(1-prior))
        else:
            assert params['loss']=='squared_error'
            baseline=np.average(yy,weights=ww)
            for label in ['max_iter','learning_rate','max_leaf_nodes','min_samples_leaf','l2_regularization','early_stopping']:
                assert params[label]==old.tail.get_params(deep=False)[label]
        baseline_error=same(model._baseline_prediction.ravel()[0],baseline,1e-10)
        bin_error=check_bins(model,xx)
        newton_error,leaves=check_first_five_newton_steps(model,xx,yy,ww,kind)
        rows.append(dict(member=name,kind=kind,n=len(yy),weight_sum=float(ww.sum()),
            exact_training_target_mask_weight_hashes=True,all26_numpy_bin_thresholds_max_error=bin_error,
            weighted_baseline_max_error=baseline_error,first5_Newton_leaf_max_error=newton_error,
            first5_Newton_verified_leaves=leaves,absolute_subset_weights_unchanged=True))
    for a,b in zip(tails['delta_hgb'].learner._bin_mapper.bin_thresholds_,tails['phase_increment'].classifier._bin_mapper.bin_thresholds_):same(a,b,0.)
    return dict(stage=stage,key=key,train_end=cutoff,fit_seed=seed,members=rows)


def prediction(folder,frame,old,mode):
    blob=load(folder/'predictor.joblib');model=blob['model']
    assert model.feature_names==blob['feature_names']==NAMES and model.mode==blob['mode']==mode
    assert blob['task']=='same_day' and blob['exploratory'] and not blob['formally_adopted']
    assert model.spec==old.spec and semantic_hash(model.original)==semantic_hash(old)
    x=frame[NAMES].to_numpy(float);lag=x[:,LAG]
    base=old.base.predict(x);old_tail=old.tail.predict(x)
    if old.spec['mode']=='gate':gate=old.gate.predict_proba(x)[:,1];fraction=gate**old.spec['power']
    else:
        assert old.spec['mode']=='blend'
        gate=np.zeros(len(x));fraction=np.full(len(x),old.spec['alpha'])
    original=base+fraction*(old_tail-base)
    if mode=='original_hgb':
        assert model.tail is None
        details=dict(tail_prediction=old_tail,raw_tail_prediction=old_tail,tail_floor_applied=np.zeros(len(x),bool))
        p=original
    elif mode=='delta_hgb':
        assert type(model.tail).__name__=='DeltaTail' and model.tail.lag_index==LAG
        delta=model.tail.learner.predict(x);raw=lag+delta
        details=dict(tail_prediction=np.maximum(0.,raw),raw_tail_prediction=raw,
            predicted_increment=delta,tail_floor_applied=raw<0)
        p=base+fraction*(details['tail_prediction']-base)
    else:
        assert mode=='phase_increment' and type(model.tail).__name__=='PhaseIncrementTail' and model.tail.lag_index==LAG
        probability=model.tail.classifier.predict_proba(x)[:,1]
        raw_rise=model.tail.rise.predict(x);raw_fall=model.tail.nonrise.predict(x)
        rise=np.maximum(0.,raw_rise);fall=np.clip(raw_fall,0.,lag)
        raw=lag+probability*raw_rise-(1-probability)*raw_fall
        tail=lag+probability*rise-(1-probability)*fall
        assert (probability>=0).all() and (probability<=1).all()
        assert (rise>=0).all() and (fall>=0).all() and (fall<=lag).all() and (tail>=-1e-12).all()
        details=dict(tail_prediction=np.maximum(0.,tail),raw_tail_prediction=raw,
            rise_probability=probability,raw_rise_magnitude=raw_rise,raw_nonrise_magnitude=raw_fall,
            phase_class_prediction=probability>=.5,predicted_tail_increment=tail-lag,
            rise_magnitude=rise,nonrise_magnitude=fall,rise_floor_applied=raw_rise<0,
            nonrise_floor_applied=raw_fall<0,nonrise_upper_applied=raw_fall>lag,tail_floor_applied=tail<0)
        p=base+fraction*(details['tail_prediction']-base)
    details.update(predicted_pm25=p,original_prediction=original,base_prediction=base,
        gate_probability=gate,mixing_fraction=fraction)
    assert np.isfinite(p).all() and (p>=0).all()
    state=semantic_hash(model);actual=model.predict_details(x)
    assert set(actual)==set(details)
    maximum=0.
    for name,values in details.items():maximum=max(maximum,same(actual[name],values,0.))
    maximum=max(maximum,same(model.predict(x),p,0.))
    assert semantic_hash(model)==state
    saved=csv(folder/'predictions.csv')
    same(saved.date.to_numpy(),frame.context_date.to_numpy(),0.)
    same(saved.observed_pm25,frame.PM25.to_numpy(float),0.);same(saved.observed_lag1,lag,0.)
    for name,values in details.items():maximum=max(maximum,same(saved[name],values,0.))
    return model,p,details,maximum,metrics(frame.PM25.to_numpy(float),p)


def classifier_diagnostics(frame,details):
    y=frame.PM25.to_numpy(float);delta=y-frame.PM25_lag1.to_numpy(float);truth=(delta>0).astype(int)
    probability=details['rise_probability'];predicted=probability>=.5
    clipped=np.clip(probability,np.finfo(float).eps,1-np.finfo(float).eps)
    ranks=pd.Series(probability).rank(method='average').to_numpy()
    n1=int(truth.sum());n0=len(y)-n1
    auc=(ranks[truth==1].sum()-n1*(n1+1)/2)/(n1*n0)
    result=dict(n=len(y),n_rise=n1,n_nonrise=n0,brier_natural=float(np.mean((probability-truth)**2)),
        logloss_natural=float(-np.mean(truth*np.log(clipped)+(1-truth)*np.log(1-clipped))),auc_natural=float(auc),
        accuracy_threshold_0p5=float((predicted==truth).mean()),true_positive=int((predicted&(truth==1)).sum()),
        false_positive=int((predicted&(truth==0)).sum()),true_negative=int((~predicted&(truth==0)).sum()),
        false_negative=int((~predicted&(truth==1)).sum()),
        rise_magnitude_MAE_on_true_rise=float(np.mean(abs(details['rise_magnitude'][truth==1]-delta[truth==1]))),
        nonrise_magnitude_MAE_on_true_nonrise=float(np.mean(abs(details['nonrise_magnitude'][truth==0]+delta[truth==0]))))
    for label,mask in [('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        result['n_'+label]=int(mask.sum());result['mean_probability_'+label]=float(probability[mask].mean()) if mask.any() else None
    return result


def endpoint_diagnostics():
    """Audit outcome-aware fixed-endpoint arithmetic without using it to select."""
    folder=OUT/'endpoint_diagnostics'
    diagnostic=read(folder/'diagnostic_audit.json')
    tracked(ROOT/'diagnose_phase_endpoint_bounds_20261015.py')
    assert diagnostic['verified'] and diagnostic['new_fits']==0
    assert diagnostic['diagnostic_only'] and diagnostic['outcome_aware'] and diagnostic['not_achievable_performance']
    assert diagnostic['selection_or_hyperparameters_changed'] is False
    assert diagnostic['configurations']==27 and diagnostic['date_rows']==11511
    assert diagnostic['band_rows']==108 and diagnostic['bin_rows']==135 and diagnostic['peak_rows']==27
    for path,digest in diagnostic['source_sha256'].items():assert sha(tracked(path))==digest
    trace=csv(folder/'all_dates_fixed_endpoint_trace.csv')
    bands=csv(folder/'fixed_endpoint_bounds_by_band.csv');bins=csv(folder/'fixed_endpoint_bounds_by_bin.csv')
    peaks=csv(folder/'actual_highest_day_endpoint_trace.csv')
    assert len(trace)==11511 and len(bands)==108 and len(bins)==135 and len(peaks)==27
    maximum=0.;checks=[]
    for path in sorted(OUT.glob('fold_*/seed_*/*/phase_increment/predictions.csv')):
        d=csv(path)
        fold=path.parents[3].name.removeprefix('fold_');seed=int(path.parents[2].name.removeprefix('seed_'));arm=path.parents[1].name
        y=d.observed_pm25.to_numpy(float);lag=d.observed_lag1.to_numpy(float)
        p=d.rise_probability.to_numpy(float);rise=d.rise_magnitude.to_numpy(float);fall=d.nonrise_magnitude.to_numpy(float)
        base=d.base_prediction.to_numpy(float);fraction=d.mixing_fraction.to_numpy(float)
        low=base+fraction*(lag-fall-base);high=base+fraction*(lag+rise-base)
        learned=low+p*(high-low);known=np.where(y>lag,high,low)
        oracle=np.minimum(np.maximum(y,low),high)
        assert (low<=high).all() and (abs(oracle-y)<=abs(learned-y)+1e-10).all()
        maximum=max(maximum,same(learned,d.predicted_pm25.to_numpy(float),1e-10))
        rows=trace.loc[trace.fold.eq(fold)&trace.seed.eq(seed)&trace.arm.eq(arm)]
        assert len(rows)==len(y);same(rows.date.to_numpy(),d.date.to_numpy(),0.)
        expected=dict(observed_pm25=y,observed_lag1=lag,learned_probability=p,observed_rise=y>lag,
            phase_class_prediction=p>=.5,learned_prediction=learned,lower_endpoint=low,upper_endpoint=high,
            true_phase_counterfactual=known,outcome_projection_lower_bound=oracle,
            target_above_upper=y>high,target_below_lower=y<low,above_upper_gap=np.maximum(0.,y-high),below_lower_gap=np.maximum(0.,low-y))
        for label,value in expected.items():maximum=max(maximum,same(rows[label],value,0.))
        br=bands.loc[bands.fold.eq(fold)&bands.seed.eq(seed)&bands.arm.eq(arm)];assert len(br)==4
        for label,mask in [('all',np.ones(len(y),bool)),('high',y>75),('gt115',y>115),('gt150',y>150)]:
            row=br.loc[br.band.eq(label)];assert len(row)==1
            ee=learned[mask]-y[mask];ke=known[mask]-y[mask];oe=oracle[mask]-y[mask]
            expected=dict(n=int(mask.sum()),n_above_upper=int((y[mask]>high[mask]).sum()),n_below_lower=int((y[mask]<low[mask]).sum()),
                learned_rmse=float(np.sqrt(np.mean(ee**2))) if len(ee) else None,
                known_phase_counterfactual_rmse=float(np.sqrt(np.mean(ke**2))) if len(ke) else None,
                interval_oracle_rmse_lower_bound=float(np.sqrt(np.mean(oe**2))) if len(oe) else None)
            maximum=max(maximum,check_numbers(expected,row.iloc[0],0.))
        bn=bins.loc[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)];assert len(bn)==5
        for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
            mask=(y>lo)&(y<=hi);ee=oracle[mask]-y[mask]
            expected=dict(n=int(mask.sum()),n_above_upper=int((y[mask]>high[mask]).sum()),n_below_lower=int((y[mask]<low[mask]).sum()),
                interval_oracle_rmse_lower_bound=float(np.sqrt(np.mean(ee**2))) if len(ee) else None)
            row=bn.loc[bn.bin_index.eq(index)];assert len(row)==1
            maximum=max(maximum,check_numbers(expected,row.iloc[0],0.))
        peak=peaks.loc[peaks.fold.eq(fold)&peaks.seed.eq(seed)&peaks.arm.eq(arm)];assert len(peak)==1
        index=int(np.argmax(y));assert peak.iloc[0].date==d.date.iloc[index]
        # Full peak values are checked against the independent per-date trace.
        for label in rows.columns:
            a=rows.iloc[index][label];b=peak.iloc[0][label]
            if isinstance(a,(str,bool,np.bool_)):assert a==b
            else:same(a,b,0.)
        checks.append(dict(fold=fold,seed=seed,arm=arm,dates=len(y),actual_peak_date=d.date.iloc[index],
            actual_peak=float(y[index]),fixed_upper_endpoint_at_actual_peak=float(high[index]),
            fixed_endpoints_and_outcome_projection_verified=True))
    assert len(checks)==27
    return dict(verified=True,new_fits=0,configurations=27,date_rows=11511,band_rows=108,bin_rows=135,peak_rows=27,
        numerical_max_abs_difference=maximum,diagnostic_only=True,outcome_aware=True,
        not_achievable_model_performance=True,not_used_for_selection=True,checks=checks)


def run():
    assert (OUT/'experiment_complete.json').exists(),'Wait until the runner completes.'
    done=read(OUT/'experiment_complete.json');protocol=read(OUT/'protocol_before_fitting.json')
    frozen=read(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_regressor_fits']==75 and done['actual_new_phase_classifier_fits']==25
    assert done['total_actual_new_fits']==100 and done['inner_bundles']==4 and done['outer_bundles']==21
    assert done['new_GAN_fits']==done['new_pollution_gate_fits']==0
    assert done['inner_metric_rows']==15 and done['outer_prediction_rows']==108 and done['outer_bin_rows']==540 and done['phase_rows']==648
    assert done['no_test_scoring'] and done['only_training_inner_selection'] and not done['old_incumbents_replaced']
    assert protocol['candidates']==CANDIDATES and protocol['fixed_methods']==FIXED and protocol['feature_names']==NAMES
    assert len(NAMES)==26 and 'PM25' not in NAMES and not any(name in NAMES for name in ['phase','delta','rise'])
    assert protocol['arms']==['real_only','bootstrap','parent_epoch100'] and protocol['seeds']==[42,2026,3407]
    assert protocol['expected_actual_fits']==dict(bundles=25,inner_bundles=4,outer_bundles=21,regressors=75,phase_classifiers=25,total=100,new_GAN=0,new_pollution_gate=0)
    assert protocol['expected_rows']==dict(inner=15,outer=108,concentration_bins=540,posthoc_phase=648)
    assert protocol['regressor_parameters']==dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.,early_stopping=False)
    assert protocol['classifier_parameters']==dict(max_iter=200,learning_rate=.05,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=1.,early_stopping=False)
    assert protocol['synthetic_per_row_weight']==.25 and protocol['nonnegative_output_protection'] and protocol['no_upper_concentration_clamp']
    assert protocol['no_outer_selection'] and protocol['no_test_scoring'] and not protocol['old_incumbents_replaced']
    assert protocol['real_only_display_slots_share_one_actual_seed42_bundle'] and protocol['existing_validation_is_exploratory']
    expected_folds={'main':['2022-02-28','2023-08-31',[2020,2021]],
        'historical_2020':['2020-02-29','2021-02-28',[2018,2019]],'historical_2021':['2021-02-28','2022-02-28',[2019,2020]]}
    assert protocol['folds']==expected_folds
    guards=protocol['guards']
    assert guards['max_high_ratio']==1.05 and guards['mean_high_ratio']==.98 and guards['max_all_ratio']==1.05
    assert guards['max_clean_ratio']==1.10 and guards['mean_absolute_bias_ratio']==.95 and guards['near_zero_abs_bias_threshold']==1.
    assert frozen['no_outer_data_used'] and frozen['protocol_sha256']==sha(OUT/'protocol_before_fitting.json')
    assert frozen['inner_metrics_sha256']==sha(OUT/'inner_metrics.csv')
    before=read(OUT/'source_integrity_before.json');after=read(OUT/'source_integrity_after.json')
    assert after['unchanged']
    for path,digest in before.items():assert after['source_sha256'][path]==digest
    for path,digest in after['source_sha256'].items():assert sha(path)==digest,path
    for path in (OUT/'code_snapshot').iterdir():assert sha(path)==sha(ROOT/path.name)==before[str((ROOT/path.name).resolve())]
    helper_tree=ast.parse(tracked(ROOT/'phase_increment_models.py').read_text(encoding='utf-8'))
    for node in ast.walk(helper_tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):assert node.func.attr!='fit'
    old_selection=read(HIGH/'inner_selection_frozen.json')['decisions']
    specs={fold:value['environment_history_26']['guarded']['spec'] for fold,value in old_selection.items()}
    assert protocol['frozen_specs']==specs
    fits=csv(OUT/'fit_counts.csv');bundles=read(OUT/'training_bundles.json')
    assert len(fits)==100 and fits.actual_new_fits.eq(1).all() and fits.seconds.ge(0).all()
    assert (fits.kind=='regressor').sum()==75 and (fits.kind=='classifier').sum()==25
    assert (fits.stage=='inner').sum()==16 and (fits.stage=='outer').sum()==84
    assert fits[['stage','key','member']].drop_duplicates().shape[0]==100 and len(bundles)==25
    for key,group in fits.groupby(['stage','key']):
        assert set(group.member)=={'delta','phase_classifier','rise_magnitude','nonrise_magnitude'} and len(group)==4
    inner=csv(OUT/'inner_metrics.csv');pairings=read(OUT/'inner_pairing_audits.json')
    summaries=read(OUT/'inner_candidate_summaries.json');inner_d=csv(OUT/'inner_phase_classifier_diagnostics.csv')
    assert len(inner)==15 and len(pairings)==5 and len(summaries)==6 and len(inner_d)==5
    needed={}
    for fold,(_,_,years) in protocol['folds'].items():
        for year in years:needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    assert sorted(needed)==[2018,2019,2020,2021]
    data=load_data('2022-02-28');inner_map={};fit_checks=[];model_checks=[];protection=[]
    prediction_error=metric_error=bin_error=phase_error=classifier_error=0.
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff=str((start-pd.Timedelta(days=1)).date());real0=data.iloc[7:].loc[data.iloc[7:].date.lt(start)]
        val0=data.loc[data.date.between(start,end)]
        real=independent_frame(real0,data,real0.index.to_numpy(int));validation=independent_frame(val0,data,val0.index.to_numpy(int))
        assert real.context_date.max()<validation.context_date.min()
        folder=OUT/'inner'/f'year_{year}'
        check_input_file(folder/'real_training_inputs.csv',real,data);check_input_file(folder/'validation_inputs.csv',validation,data)
        frame,x,y,delta,rise,w=training_arrays(real,None);first_old=None;states=None
        for sid,spec in routes.items():
            source=QOUT/'inner'/f'year_{year}'/sid/'squared_error'
            old=load(source/'predictor.joblib')['model']
            assert old.feature_names==NAMES and old.spec==spec and old.tail.random_state==42
            pairing=next(row for row in pairings if row['year']==year and row['spec_id']==sid)
            assert Path(pairing['source_model'])==source/'predictor.joblib' and pairing['shared_same_year_bundle']
            assert pairing['base_hash']==joblib.hash(old.base) and pairing['gate_hash']==joblib.hash(old.gate)
            if first_old is None:first_old=old
            else:
                assert semantic_hash(first_old.base)==semantic_hash(old.base) and semantic_hash(first_old.tail)==semantic_hash(old.tail)
            tails={}
            for mode in FIXED:
                model,p,details,error,metric=prediction(folder/sid/mode,validation,old,mode)
                prediction_error=max(prediction_error,error)
                row=inner.loc[inner.year.eq(year)&inner.spec_id.eq(sid)&inner.candidate.eq(mode)]
                assert len(row)==1 and row.iloc[0].n_train==len(real) and row.iloc[0].train_end==cutoff
                metric_error=max(metric_error,check_numbers({k:v for k,v in metric.items() if k in row},row.iloc[0]))
                inner_map[(year,sid,mode)]=metric
                if mode=='original_hgb':same(p,csv(source/'predictions.csv').predicted_pm25.to_numpy(float),0.)
                else:
                    tails[mode]=model.tail
                    protection.append(dict(stage='inner',year=year,spec_id=sid,mode=mode,
                        **{name:int(values.sum()) for name,values in details.items() if name.endswith('_applied')}))
                if mode=='phase_increment':
                    dd=inner_d.loc[inner_d.year.eq(year)&inner_d.spec_id.eq(sid)];assert len(dd)==1
                    classifier_error=max(classifier_error,check_numbers(classifier_diagnostics(validation,details),dd.iloc[0]))
            if states is None:
                fit_checks.append(check_bundle(folder/'fitted_bundle',tails,frame,x,y,delta,rise,w,42,cutoff,first_old,'inner',f'year_{year}',protocol))
                states=semantic_hash(tails)
            else:assert semantic_hash(tails)==states
    assert len(fit_checks)==4
    decisions=[]
    for fold,(_,_,years) in protocol['folds'].items():
        sid=specs[fold]['id'];comparisons=[]
        for candidate in CANDIDATES:
            outcomes=[]
            for year in years:
                old,new=[inner_map[(year,sid,label)] for label in ['original_hgb',candidate]]
                ob,nb=abs(old['bias_high']),abs(new['bias_high'])
                outcomes.append(dict(year=year,high_ratio=new['rmse_high']/old['rmse_high'],overall_ratio=new['rmse_all']/old['rmse_all'],
                    clean_ratio=new['rmse_clean']/old['rmse_clean'],abs_bias_ratio=nb/ob if ob>=1 else None,near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True))
            mh=float(np.mean([r['high_ratio'] for r in outcomes]));ma=float(np.mean([r['overall_ratio'] for r in outcomes]))
            relative=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None];mb=float(np.mean(relative)) if relative else 1.
            passed=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if relative else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            expected=dict(mean_high_ratio=mh,mean_abs_bias_ratio=mb,mean_overall_ratio=ma,eligible=passed,score=.6*mh+.3*mb+.1*ma)
            saved=next(row for row in summaries if row['fold']==fold and row['candidate']==candidate)
            assert saved['inner_years']==years;check_numbers(expected,saved)
            for actual,stored in zip(outcomes,saved['outcomes']):check_numbers(actual,stored)
            comparisons.append(dict(fold=fold,candidate=candidate,outcomes=outcomes,inner_years=years,**expected))
        valid=[r for r in comparisons if r['eligible']]
        selected=min(valid,key=lambda r:(r['score'],r['candidate']))['candidate'] if valid else 'original_hgb'
        decision=frozen['decisions'][fold]
        assert decision['selected_candidate']==selected and decision['fallback']==(not bool(valid))
        assert decision['spec']==specs[fold] and decision['inner_years']==years and decision['comparisons']==comparisons
        decisions.append(dict(fold=fold,selected=selected,comparisons=comparisons))
    # Outer outcome metrics are opened only after every independent inner
    # comparison and frozen decision has been completely reconstructed.
    data=load_data('2023-08-31')
    outer=csv(OUT/'validation_metrics.csv');bins=csv(OUT/'concentration_bin_metrics.csv');phases=csv(OUT/'phase_metrics.csv')
    diagnostics=csv(OUT/'phase_classifier_diagnostics.csv');pairings=read(OUT/'outer_pairing_audits.json')
    assert len(outer)==108 and len(bins)==540 and len(phases)==648 and len(pairings)==27 and len(diagnostics)==27
    mapping=dict(real_only='real_only',bootstrap='bootstrap',parent_epoch100='original_direction')
    actual_bundles=aliases=0;quality_checks=[]
    for fold,(cutoff,val_end,_) in protocol['folds'].items():
        inventory=csv(OLD/f'fold_{fold}/eligible_training_clusters.csv');ids=inventory.endpoint_id.to_numpy(int)
        real=independent_frame(data.iloc[ids],data,ids)
        val0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)];validation=independent_frame(val0,data,val0.index.to_numpy(int))
        assert real.context_date.max()<=cutoff<validation.context_date.min()
        folder=OUT/f'fold_{fold}';check_input_file(folder/'real_training_inputs.csv',real,data);check_input_file(folder/'validation_inputs.csv',validation,data)
        yv=validation.PM25.to_numpy(float);selected=frozen['decisions'][fold]['selected_candidate'];real_state=None;real_fit_metadata_hash=None
        quota=read(OLD/f'fold_{fold}/quota_capped_inverse.json');prep=read(OLD/f'fold_{fold}/fold_preprocessing.json');centers=csv(OLD/f'fold_{fold}/cluster_centers.csv')
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                dest=folder/f'seed_{seed}'/arm;reference=HIGH/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26'/mapping[arm]/'guarded'
                old=load(reference/'predictor.joblib')['model'];assert old.spec==specs[fold] and old.feature_names==NAMES
                extra=generated(data,fold,seed,arm,cutoff);ng=0 if extra is None else len(extra)
                frame,x,y,delta,rise,w=training_arrays(real,extra)
                if extra is not None:
                    check_input_file(dest/'generated_training.csv',extra,data,is_generated=arm=='parent_epoch100')
                    if arm=='parent_epoch100':
                        quality=physical_quality(extra,data.loc[data.date.le(cutoff)],quota['total'])
                        check_numbers(quality,read(dest/'generator_quality.json'));assert quality['passed']
                        same(classify(extra,prep['selection']['selected'],centers,prep['clustering']),extra.assigned_cluster.to_numpy(int),0.)
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']),0.);assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                        quality_checks.append(dict(fold=fold,seed=seed,AP_assignments_exact=True,quotas_exact=True,**quality))
                pairing=next(row for row in pairings if row['fold']==fold and row['seed']==seed and row['arm']==arm)
                reused=arm=='real_only' and seed!=42;fit_seed=int(old.tail.random_state)
                assert pairing['actual_new_bundle']==(not reused) and pairing['cache_reused']==reused and pairing['fit_seed']==fit_seed
                assert Path(pairing['source_model'])==reference/'predictor.joblib'
                for name,values in [('x',x),('y',y),('sample_weight',w)]:assert pairing[name+'_sha256']==array_sha(values),(fold,seed,arm,name)
                assert pairing['base_hash']==joblib.hash(old.base) and pairing['gate_hash']==joblib.hash(old.gate)
                check_numbers(dict(n_real=len(real),n_generated=ng,real_weight_sum=float(w[:len(real)].sum()),synthetic_weight_sum=.25*ng),pairing)
                predictions={};tails={}
                for objective in OBJECTIVES:
                    mode=selected if objective=='training_selected' else objective
                    model,p,details,error,metric=prediction(dest/objective,validation,old,mode)
                    prediction_error=max(prediction_error,error);predictions[objective]=p
                    row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(row)==1;row=row.iloc[0]
                    assert row.selected_candidate==selected and row.n_real==len(real) and row.n_generated==ng
                    metric_error=max(metric_error,check_numbers({k:v for k,v in metric.items() if k in row},row))
                    peak=int(np.argmax(yv));maximum=int(np.argmax(p))
                    assert row.peak_date==validation.context_date.iloc[peak] and row.maximum_prediction_date==validation.context_date.iloc[maximum]
                    check_numbers(dict(peak_observed=yv[peak],peak_prediction=p[peak],maximum_prediction=p[maximum],observed_at_maximum_prediction=yv[maximum]),row,0.)
                    if objective=='original_hgb':same(p,csv(reference/'predictions.csv').predicted_pm25.to_numpy(float),0.)
                    elif objective in CANDIDATES:tails[objective]=model.tail
                    if objective=='phase_increment':
                        dd=diagnostics.loc[diagnostics.fold.eq(fold)&diagnostics.seed.eq(seed)&diagnostics.arm.eq(arm)];assert len(dd)==1
                        classifier_error=max(classifier_error,check_numbers(classifier_diagnostics(validation,details),dd.iloc[0]))
                    if objective!='training_selected':
                        protection.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,mode=mode,
                            **{name:int(values.sum()) for name,values in details.items() if name.endswith('_applied')}))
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
                    model_checks.append(dict(fold=fold,seed=seed,arm=arm,objective=objective,original26_only_inference=True,
                        no_observed_phase_in_inference=True,base_gate_route_preserved=True,formula_and_reload_exact=True))
                assert set(tails)==set(CANDIDATES)
                assert len(pairing['tails_hash'])==32 and all(char in '0123456789abcdef' for char in pairing['tails_hash'])
                if reused:
                    assert not (dest/'fitted_bundle').exists() and real_state==semantic_hash(tails);aliases+=1
                    assert pairing['tails_hash']==real_fit_metadata_hash
                else:
                    fit_checks.append(check_bundle(dest/'fitted_bundle',tails,frame,x,y,delta,rise,w,fit_seed,cutoff,old,
                        'outer',f'{fold}/{seed}/{arm}',protocol));actual_bundles+=1
                    if arm=='real_only':real_state=semantic_hash(tails);real_fit_metadata_hash=pairing['tails_hash']
                same(predictions['training_selected'],predictions[selected],0.)
                assert sha(dest/'training_selected/predictor.joblib')==sha(dest/selected/'predictor.joblib')
    assert actual_bundles==21 and aliases==6 and len(fit_checks)==25 and len(quality_checks)==9
    assert len(list(OUT.glob('inner/year_*/fitted_bundle/training_audit.json')))==4
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_bundle/training_audit.json')))==21
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==108
    for bundle in bundles:
        record=read(Path(bundle['folder'])/'training_audit.json');assert {k:v for k,v in bundle.items() if k!='folder'}==record
    events=[json.loads(line) for line in tracked(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[row for row in events if row['event']=='bundle_fitted']
    assert len(fitted)==25 and [row['bundles'] for row in fitted]==list(range(1,26))
    assert [row['actual_new_fits'] for row in fitted]==list(range(4,101,4))
    selected_index=next(i for i,row in enumerate(events) if row['event']=='selection_frozen')
    assert all(i>selected_index for i,row in enumerate(events) if row.get('stage')=='outer' or row['event']=='outer_arm_complete')
    assert events[-1]['event']=='experiment_complete' and events[-1]['total_actual_new_fits']==100
    endpoint_checks=endpoint_diagnostics()
    for path,digest in after['source_sha256'].items():assert sha(path)==digest,path
    for path,digest in SOURCES.items():assert sha(path)==digest,path
    result=dict(verified=True,status='passed',new_model_fits_by_audit=0,
        actual_training_bundles=25,actual_inner_bundles=4,actual_outer_bundles=21,
        actual_new_regressor_fits=75,actual_new_phase_classifier_fits=25,total_actual_new_fits=100,
        new_GAN_fits=0,new_pollution_gate_fits=0,inner_metric_rows=15,outer_prediction_rows=108,
        outer_bin_rows=540,outer_phase_rows=648,inner_classifier_diagnostics=5,outer_classifier_diagnostics=27,
        real_only_reused_display_slots=6,unique_real_only_bundles=3,
        saved_prediction_max_abs_difference=prediction_error,metric_max_abs_difference=metric_error,
        bin_max_abs_difference=bin_error,phase_max_abs_difference=phase_error,classifier_diagnostic_max_abs_difference=classifier_error,
        independent_current_X26_y_delta_phase_masks_weight_hashes_verified=True,
        experts_use_original_absolute_subset_weights_without_renormalization=True,
        weighted_classifier_prior_and_expert_baselines_verified=True,
        all100_models_all26_feature_bin_thresholds_verified=True,
        all100_models_first5_Newton_leaf_equations_verified=True,
        no_observed_current_PM_or_true_phase_used_for_inference=True,
        original_base_pollution_gate_spec_preserved=True,all_training_selection_reconstructed_before_outer_scores=True,
        joint_bundle_and_separate_predictors_compared_by_recursive_semantic_hash=True,
        pre_serialization_joblib_hash_used_only_for_real_only_reuse_metadata=True,
        real_only_weights_normalized=True,synthetic_per_row_weight=.25,
        old_GAN_current_float32_values_and_real_history_contexts_unchanged=True,
        all9_original_GAN_AP_assignments_quotas_and_physics_passed=True,
        rise_nonnegative_and_nonrise_magnitude_capped_at_observed_lag=True,
        no_upper_concentration_prediction_clipping=True,no_old_test_target_parse_after_20230831=True,
        no_old_test_scoring=True,no_incumbent_replacement=True,existing_validation_is_exploratory=True,
        old_sources_and_code_snapshots_unchanged=True,decisions=decisions,
        fit_checks=fit_checks,GAN_quality_checks=quality_checks,outer_model_checks=model_checks,
        protection_counts=protection,endpoint_diagnostic_checks=endpoint_checks,
        source_sha256=SOURCES,auditor_script_sha256=sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    omit=['fit_checks','GAN_quality_checks','outer_model_checks','protection_counts','source_sha256','endpoint_diagnostic_checks']
    print(json.dumps({key:value for key,value in result.items() if key not in omit},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    try:
        with threadpool_limits(4):run()
    except Exception:
        if OUT.exists():(OUT/'integrity_audit_failed.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
