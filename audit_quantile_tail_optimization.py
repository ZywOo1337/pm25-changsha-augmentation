"""Independent no-fit reconstruction of the fixed q75 tail experiment."""
from pathlib import Path
import hashlib
import json
import traceback

import run_experiment  # sklearn/OpenMP initialization before estimator reload.
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/quantile_tail_optimization_20261014'
HIGH = ROOT/'outputs/high_concentration_optimization_20261014'
ALIGN = ROOT/'outputs/temporal_alignment_factorial_20261014'
FIRST = ROOT/'outputs/temporal_consistency_gan_20261014'
OLD = ROOT/'outputs/class_consistency_20261013'
SOURCE = ROOT/'data/supplied_data.csv'
PRIMITIVES = ['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
FULL = PRIMITIVES+['WS','DI','RI_proxy']
HISTORY = ['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
NAMES = FULL[1:]+HISTORY
OBJECTIVES = ['squared_error','quantile_0p75','training_selected']
SOURCES, MODEL_ROWS, METRIC_ROWS = {}, [], []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    SOURCES[str(path)] = sha(path)
    return json.loads(Path(path).read_text(encoding='utf-8'))


def csv(path):
    SOURCES[str(path)] = sha(path)
    return pd.read_csv(path,float_precision='round_trip')


def array_sha(values):
    a=np.ascontiguousarray(values)
    return hashlib.sha256(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes()).hexdigest()


def helper_array_sha(values):
    a=np.ascontiguousarray(values)
    return hashlib.sha256(json.dumps([str(a.dtype),list(a.shape)]).encode('ascii')+a.tobytes()).hexdigest()


def semantic_hash(value):
    """Value fingerprint; structured-array padding and strides are not state.

    joblib's fitted-time and reload-time hashes need not be equal because tree
    node records contain padding bytes. Named node fields are checked here.
    """
    digest=hashlib.sha256()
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
            # Cython loss/link objects have no Python attributes. Their class
            # identifies the algorithm; Python loss attributes carry parameters.
            digest.update(str(v) .split(' object at ')[0].encode() if isinstance(v,type) else b'no-python-state')
    append(value)
    return digest.hexdigest()


def load_data(end):
    # Date-only inventory, then parse concentration/environment fields only in
    # the required prefix. The old test concentration columns are never parsed.
    dates=pd.to_datetime(pd.read_csv(SOURCE,usecols=['Date']).Date.astype(str),format='%Y%m%d')
    assert dates.is_monotonic_increasing
    d=pd.read_csv(SOURCE,nrows=int(dates.le(end).sum()),float_precision='round_trip')
    d['date']=pd.to_datetime(d.Date.astype(str),format='%Y%m%d')
    assert d.date.max()==pd.Timestamp(end)
    d['RH']=d.RH.clip(0,100)
    d['WS']=np.hypot(d.U10,d.V10);d['DI']=d.BLH*d.WS;d['RI_proxy']=d.NO2+d.MDA8
    s=d.PM25.shift(1)
    d['PM25_lag1']=s;d['PM25_lag2']=d.PM25.shift(2);d['PM25_lag3']=d.PM25.shift(3)
    d['PM25_past_mean3']=s.rolling(3,min_periods=3).mean()
    d['PM25_past_mean7']=s.rolling(7,min_periods=7).mean()
    d['PM25_past_std7']=s.rolling(7,min_periods=7).std(ddof=0)
    assert d.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    return d


def weights(real_y,n_generated,scheme):
    assert scheme=='flat_8'
    raw=np.where(real_y>75.,8.,1.)
    return np.r_[raw/raw.mean(),np.full(n_generated,.25)]


def independent_metrics(y,p):
    e=p-y; high=y>75; phigh=p>75
    tp=int((high&phigh).sum());fp=int((~high&phigh).sum());fn=int((high&~phigh).sum())
    sse=float(e@e);sst=float((y-y.mean())@(y-y.mean()))
    result=dict(n=len(y),n_pollution=int(high.sum()),rmse_all=float(np.sqrt(np.mean(e*e))),
        mae=float(np.mean(abs(e))),r2=float(1-sse/sst),bias_all=float(e.mean()),
        n_negative_prediction=int((p<0).sum()),largest_5_error_SSE_fraction=float(np.sort(e*e)[-5:].sum()/sse),
        pollution_precision=tp/(tp+fp) if tp+fp else 0.,pollution_recall=tp/(tp+fn) if tp+fn else 0.,
        pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    for label, mask in [('pollution',high),('clean',y<=75),('gt115',y>115),('gt150',y>150)]:
        r=e[mask]
        if label!='pollution':result['n_'+label]=int(mask.sum())
        result['rmse_'+label]=float(np.sqrt(np.mean(r*r))) if len(r) else None
        result['mae_'+label]=float(np.mean(abs(r))) if len(r) else None
        result['bias_'+label]=float(r.mean()) if len(r) else None
        if label!='clean':
            result['below_fraction_'+label]=float(np.mean(r<0)) if len(r) else None
            result['above_fraction_'+label]=float(np.mean(r>0)) if len(r) else None
            result['sign_imbalance_'+label]=abs(float(np.mean(r<0))-float(np.mean(r>0))) if len(r) else None
            result['median_error_'+label]=float(np.median(r)) if len(r) else None
    return result


def compare_metrics(expected,saved):
    maximum=0.
    for key,value in expected.items():
        if key not in saved:continue
        other=saved[key]
        if value is None:
            assert other is None or pd.isna(other),(key,value,other)
        else:
            assert not pd.isna(other),(key,value,other)
            difference=abs(float(value)-float(other));maximum=max(maximum,difference)
            assert difference<=1e-10,(key,value,other,difference)
    return maximum


def pair_models(mse,q75,features):
    assert mse.feature_names==q75.feature_names==features==NAMES
    assert mse.spec==q75.spec
    assert mse.base is not None and mse.tail is not None and q75.tail is not None
    assert semantic_hash(mse.base)==semantic_hash(q75.base)
    assert semantic_hash(mse.gate)==semantic_hash(q75.gate)
    original,new=mse.tail.get_params(deep=False),q75.tail.get_params(deep=False)
    changed=sorted(k for k in original if joblib.hash(original[k])!=joblib.hash(new[k]))
    assert changed==['loss','quantile'] and original['loss']=='squared_error' and original['quantile'] is None
    assert new['loss']=='quantile' and new['quantile']==.75
    assert type(mse.tail) is type(q75.tail)
    return dict(base_hash=joblib.hash(mse.base),gate_hash=joblib.hash(mse.gate),
        mse_tail_hash=joblib.hash(mse.tail),q75_tail_hash=joblib.hash(q75.tail),changed_params=changed,
        base_semantic_sha256=semantic_hash(mse.base),gate_semantic_sha256=semantic_hash(mse.gate))


def predict_check(folder,validation):
    path=folder/'predictor.joblib';SOURCES[str(path)]=sha(path)
    blob=joblib.load(path);model=blob['model'];features=blob['feature_names']
    assert features==NAMES and model.feature_names==NAMES
    x=validation[features].to_numpy(float);y=validation.PM25.to_numpy(float)
    saved=csv(folder/'predictions.csv')
    assert saved.date.tolist()==validation.date.dt.strftime('%Y-%m-%d').tolist()
    np.testing.assert_array_equal(saved.observed_pm25.to_numpy(),y)
    before=joblib.hash(model)
    p,base,tail,prob,fraction=model.predict_components(x)
    if model.spec['mode']=='gate':
        independent_fraction=model.gate.predict_proba(x)[:,1]**model.spec['power']
    else:
        independent_fraction=np.full(len(x),model.spec['alpha'])
    expected=base+independent_fraction*(tail-base)
    assert np.isfinite(p).all()
    max_error=0.
    for name,values in [('predicted_pm25',p),('base_prediction',base),('tail_prediction',tail),
                        ('gate_probability',prob),('mixing_fraction',fraction)]:
        difference=float(np.abs(saved[name].to_numpy()-values).max());max_error=max(max_error,difference)
        assert difference<=1e-10,(folder,name,difference)
    np.testing.assert_array_equal(p,model.predict(x))
    np.testing.assert_array_equal(p,expected)
    assert joblib.hash(model)==before
    return model,independent_metrics(y,p),max_error,p


def verify_helper(audit,x,y,w,reference,new,pre_fit_reference_loaded=True):
    expected={name:helper_array_sha(value) for name,value in [('x',x),('y',y),('sample_weight',w)]}
    assert audit['training_array_sha256']==expected
    assert audit['changed_params']==['loss','quantile'] and audit['quantile_fixed']==.75
    assert audit['reference_composite_hash_before']==audit['reference_composite_hash_after']
    if pre_fit_reference_loaded:
        assert audit['base_shared_hash']==joblib.hash(reference.base,hash_name='sha1')
        assert audit['gate_shared_hash']==joblib.hash(reference.gate,hash_name='sha1')
    assert audit['original_spec_hash']==joblib.hash(reference.spec,hash_name='sha1')
    assert audit['actual_new_tail_fits']==1 and audit['new_base_fits']==audit['new_gate_fits']==0
    assert audit['weights_passed_unchanged'] and audit['no_training_weight_renormalization']
    assert audit['sample_weight_total']==float(w.sum())
    assert audit['reference_tail_params']==reference.tail.get_params(deep=False)
    assert audit['quantile_tail_params']==new.tail.get_params(deep=False)


def generated(data,fold,seed,arm,train_end):
    if arm=='real_only':return None
    old=OLD/f'fold_{fold}'
    if arm=='bootstrap':
        inventory=csv(old/'eligible_training_clusters.csv')
        q=np.asarray(read(old/'quota_capped_inverse.json')['quotas'],int)
        rng=np.random.default_rng(seed+811)
        position=np.concatenate([rng.choice(np.flatnonzero(inventory.cluster.to_numpy()==c),size=count,replace=True)
                                 for c,count in enumerate(q) if count])
        ids=inventory.endpoint_id.to_numpy(int)[position]
        return data.iloc[ids][FULL+HISTORY].copy().reset_index(drop=True)
    folder=ALIGN/f'fold_{fold}'/f'seed_{seed}'/arm
    assert read(folder/'quality.json')['passed']
    frame=csv(folder/'synthetic.csv');frame[FULL]=frame[FULL].astype(np.float32)
    ids=frame.context_id.to_numpy(int)
    assert data.date.iloc[ids].le(train_end).all()
    for name in HISTORY:frame[name]=data[name].iloc[ids].to_numpy(float)
    return frame


def run():
    if not (OUT/'experiment_complete.json').exists():
        print(json.dumps(dict(ready=False,waiting_for='experiment_complete.json')));return
    done=read(OUT/'experiment_complete.json');protocol=read(OUT/'protocol_before_fitting.json')['protocol']
    frozen=read(OUT/'inner_selection_frozen.json');inner_done=read(OUT/'inner_complete.json')
    assert done['completed'] and protocol['fixed_quantile']==.75
    assert frozen['protocol_sha256']==sha(OUT/'protocol_before_fitting.json')
    assert frozen['metrics_sha256']==sha(OUT/'inner_metrics.csv')
    assert frozen['comparisons_sha256']==sha(OUT/'inner_comparisons.csv')
    assert protocol['original_spec_sha256']==sha(HIGH/'inner_selection_frozen.json')
    assert protocol['source_sha256']==sha(SOURCE)
    assert protocol['altered_parameter_names']==['loss','quantile']
    old_specs=read(HIGH/'inner_selection_frozen.json')['decisions']
    byfold={fold:v['environment_history_26']['guarded']['spec'] for fold,v in old_specs.items()}
    assert byfold==protocol['specs']
    for stage in ['inner','outer']:
        for name,value in read(OUT/f'runtime_code_sha256_{stage}.json').items():
            assert sha(ROOT/name)==sha(OUT/'code_snapshot'/name)==value
    inner_metrics=csv(OUT/'inner_metrics.csv');old_inner=csv(HIGH/'inner_real_only_metrics.csv')
    annual_specs={}
    for fold,(_,_,years) in protocol['folds'].items():
        for year in years:annual_specs.setdefault(year,{})[byfold[fold]['id']]=byfold[fold]
    inner_data=load_data('2022-02-28'); inner_objects={}; metric_map={}
    predictions_max=metrics_max=old_controls_max=0.
    actual_inner_parts={'base':set(),'mse_tail':set(),'q75_tail':set(),'gate':set()}
    for year,specs in sorted(annual_specs.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        train=inner_data.iloc[7:].loc[inner_data.iloc[7:].date.lt(start)]
        validation=inner_data.loc[inner_data.date.between(start,end)]
        assert train.date.max()<validation.date.min()
        x=train[NAMES].to_numpy(float);y=train.PM25.to_numpy(float);w=weights(y,0,'flat_8')
        models={}
        for sid,spec in specs.items():
            folder=OUT/'inner'/f'year_{year}'/sid
            loaded={}
            for objective in ['squared_error','quantile_0p75']:
                model,metric,difference,_=predict_check(folder/objective,validation)
                predictions_max=max(predictions_max,difference);loaded[objective]=model
                row=inner_metrics.loc[inner_metrics.year.eq(year)&inner_metrics.spec_id.eq(sid)&inner_metrics.objective.eq(objective)]
                assert len(row)==1
                metrics_max=max(metrics_max,compare_metrics(metric,row.iloc[0]))
                assert row.iloc[0].n_train==len(train) and row.iloc[0].train_end==str(train.date.max().date())
                metric_map[(year,sid,objective)]=metric
                if objective=='squared_error':
                    old=old_inner.loc[old_inner.year.eq(year)&old_inner.feature_set.eq('environment_history_26')&old_inner.candidate.eq(sid)]
                    assert len(old)==1
                    old_controls_max=max(old_controls_max,compare_metrics(metric,old.iloc[0]))
                MODEL_ROWS.append(dict(stage='inner',year=year,spec_id=sid,objective=objective,reload_prediction_max_error=difference))
            hashes=pair_models(loaded['squared_error'],loaded['quantile_0p75'],NAMES)
            assert loaded['squared_error'].spec==spec
            pairing=read(folder/'pairing_audit.json')
            assert pairing['training_X_sha256']==array_sha(x) and pairing['training_y_sha256']==array_sha(y)
            assert pairing['tail_weights_sha256']==array_sha(w)
            for key,h in [('base',hashes['base_hash']),('mse_tail',hashes['mse_tail_hash']),('q75_tail',hashes['q75_tail_hash'])]:
                actual_inner_parts[key].add((year,h))
            if loaded['squared_error'].gate is not None:actual_inner_parts['gate'].add((year,hashes['gate_hash']))
            models[sid]=loaded;inner_objects[(year,sid)]=loaded
            assert pairing['actual_route_base_hash']==pairing['quantile_base_hash']
            assert pairing['actual_route_gate_hash']==pairing['quantile_gate_hash']
        reference_sid=next(iter(specs))
        for sid in specs:
            pairing=read(OUT/'inner'/f'year_{year}'/sid/'pairing_audit.json')
            assert pairing['q75_tail_shared_with_reference_route']==reference_sid
            verify_helper(pairing['quantile_model_audit'],x,y,w,
                          models[reference_sid]['squared_error'],models[sid]['quantile_0p75'],pre_fit_reference_loaded=False)
    assert len(inner_metrics)==10
    assert sum(len(actual_inner_parts[k]) for k in ['base','mse_tail','q75_tail'])==inner_done['new_regressor_fits']==12
    assert len(actual_inner_parts['gate'])==inner_done['new_real_only_gate_fits']==3
    comparisons=csv(OUT/'inner_comparisons.csv');decisions=[];guard_rows=[]
    guards=protocol['guards_each_annual_window']
    for fold,(_,_,years) in protocol['folds'].items():
        sid=byfold[fold]['id'];passes=[]
        for year in years:
            old,new=[metric_map[(year,sid,o)] for o in ['squared_error','quantile_0p75']]
            near=abs(old['bias_pollution'])<1.
            bias_ok=abs(new['bias_pollution'])<=abs(old['bias_pollution']) if near else abs(new['bias_pollution'])/abs(old['bias_pollution'])<=guards['high_absolute_bias_ratio_max']
            calculations=dict(high_rmse_ratio=new['rmse_pollution']/old['rmse_pollution'],
                high_abs_bias_ratio=abs(new['bias_pollution'])/max(abs(old['bias_pollution']),1e-8),
                overall_rmse_ratio=new['rmse_all']/old['rmse_all'],clean_rmse_ratio=new['rmse_clean']/old['rmse_clean'],
                sign_imbalance_change=new['sign_imbalance_pollution']-old['sign_imbalance_pollution'])
            accepted=bool(calculations['high_rmse_ratio']<=guards['high_rmse_ratio_max'] and bias_ok
                and calculations['overall_rmse_ratio']<=guards['overall_rmse_ratio_max']
                and calculations['clean_rmse_ratio']<=guards['clean_rmse_ratio_max'] and calculations['sign_imbalance_change']<=1e-12)
            stored=comparisons.loc[comparisons.fold.eq(fold)&comparisons.year.eq(year)]
            assert len(stored)==1 and bool(stored.iloc[0].guard_passed)==accepted
            assert bool(stored.iloc[0].near_zero_original_bias)==near and bool(stored.iloc[0].absolute_bias_guard_passed)==bias_ok
            compare_metrics(calculations,stored.iloc[0]);passes.append(accepted)
            guard_rows.append(dict(fold=fold,year=year,accepted=accepted,bias_pass=bias_ok,**calculations))
        selected='quantile_0p75' if all(passes) else 'squared_error'
        assert frozen['decisions'][fold]['selected_objective']==selected
        assert frozen['decisions'][fold]['spec']==byfold[fold]
        decisions.append(dict(fold=fold,selected=selected,exact=True,each_year_pass=passes))
    # Only after the training-only decisions are checked do outer metrics load.
    data=load_data('2023-08-31');outer=csv(OUT/'validation_metrics.csv');bin_table=csv(OUT/'concentration_bin_metrics.csv')
    pairing_rows=read(OUT/'outer_pairing_audits.json');fit_rows=csv(OUT/'fit_counts.csv')
    assert len(outer)==done['prediction_rows']==108 and len(bin_table)==done['bin_rows']==540
    old_hashes_before={}; expected_fit_keys=set();selection_alias_count=0;bin_max=0.;real_only_hashes={}
    for fold,(end,val_end,_) in protocol['folds'].items():
        ids=csv(OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids];validation=data.loc[data.date.gt(end)&data.date.le(val_end)]
        assert real.date.max()<=pd.Timestamp(end)
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                source=HIGH/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26/real_only/guarded' if arm=='real_only' else ALIGN/f'fold_{fold}'/f'seed_{seed}'/'predictors'/arm/'weight_0.25/history26_guarded'
                source_path=source/'predictor.joblib';old_hashes_before[str(source_path)]=sha(source_path)
                old_blob=joblib.load(source_path);mse_source=old_blob['model'];source_predictions=csv(source/'predictions.csv')
                frame=generated(data,fold,seed,arm,end)
                x=real[NAMES].to_numpy(float);y=real.PM25.to_numpy(float);ng=0 if frame is None else len(frame)
                if frame is not None:x=np.concatenate([x,frame[NAMES].to_numpy(float)]);y=np.r_[y,frame.PM25.to_numpy(float)]
                w=weights(real.PM25.to_numpy(float),ng,'flat_8')
                pairing=next(r for r in pairing_rows if r['fold']==fold and r['seed']==seed and r['arm']==arm)
                assert pairing['X_sha256']==array_sha(x) and pairing['y_sha256']==array_sha(y) and pairing['weights_sha256']==array_sha(w)
                assert pairing['source_model_sha256']==sha(source_path)
                assert pairing['n_real']==len(real) and pairing['n_generated']==ng
                assert np.isclose(pairing['real_weight_total'],len(real)) and pairing['synthetic_weight_total']==.25*ng
                assert pairing['synthetic_per_row_weight']==.25
                key=(fold,arm,joblib.hash(mse_source));actual_fit=key not in expected_fit_keys;expected_fit_keys.add(key)
                saved_fit=fit_rows.loc[fit_rows.fold.eq(fold)&fit_rows.seed.eq(seed)&fit_rows.arm.eq(arm)]
                assert len(saved_fit)==1 and saved_fit.iloc[0].new_quantile_regressor_fits==int(actual_fit)
                assert saved_fit.iloc[0].new_gate_fits==0
                models={};predictions={}
                for objective in OBJECTIVES:
                    folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm/objective
                    model,metric,difference,p=predict_check(folder,validation)
                    predictions_max=max(predictions_max,difference);models[objective]=model;predictions[objective]=p
                    row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(row)==1 and row.iloc[0].selected_objective==frozen['decisions'][fold]['selected_objective']
                    metrics_max=max(metrics_max,compare_metrics(metric,row.iloc[0]))
                    if objective=='squared_error':
                        assert semantic_hash(model)==semantic_hash(mse_source)
                        np.testing.assert_array_equal(p,source_predictions.predicted_pm25.to_numpy())
                    MODEL_ROWS.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,objective=objective,
                        reload_prediction_max_error=difference,training_X_sha256=array_sha(x),weights_sha256=array_sha(w)))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(validation.PM25.to_numpy()>lo)&(validation.PM25.to_numpy()<=hi);e=p[mask]-validation.PM25.to_numpy()[mask]
                        rowbin=bin_table.loc[bin_table.fold.eq(fold)&bin_table.seed.eq(seed)&bin_table.arm.eq(arm)&bin_table.objective.eq(objective)&bin_table.bin_index.eq(index)]
                        assert len(rowbin)==1
                        expected=dict(n=len(e),rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                            bias=float(e.mean()) if len(e) else None,below_fraction=float(np.mean(e<0)) if len(e) else None)
                        bin_max=max(bin_max,compare_metrics(expected,rowbin.iloc[0]))
                hashes=pair_models(models['squared_error'],models['quantile_0p75'],NAMES)
                assert hashes['base_hash']==pairing['base_model_hash'] and hashes['gate_hash']==pairing['gate_model_hash']
                assert hashes['mse_tail_hash']==pairing['mse_tail_hash']
                # Fresh fitted tail hash is recorded at fit time; preserved
                # parameters, initial value, nodes and predictions are audited
                # after reload rather than comparing record-padding bytes.
                verify_helper(pairing['helper_audit'],x,y,w,mse_source,models['quantile_0p75'])
                selected=frozen['decisions'][fold]['selected_objective']
                np.testing.assert_array_equal(predictions['training_selected'],predictions[selected]);selection_alias_count+=1
                assert semantic_hash(models['training_selected'])==semantic_hash(models[selected])
                if arm=='real_only':
                    real_only_hashes.setdefault(fold,{}).setdefault('source',set()).add(joblib.hash(mse_source))
                    real_only_hashes[fold].setdefault('q75',set()).add(joblib.hash(models['quantile_0p75']))
    assert len(expected_fit_keys)==done['new_outer_quantile_regressor_fits']==30
    assert all(len(v['source'])==len(v['q75'])==1 for v in real_only_hashes.values())
    assert all(sha(path)==value for path,value in old_hashes_before.items())
    assert all(sha(path)==value for path,value in SOURCES.items())
    first_sources=read(ALIGN/'diagnostics/immutable_first_phase_source_manifest.json')['sha256']
    assert all(sha(path)==value for path,value in first_sources.items())
    frozen_science=read(FIRST/'runtime_code_sha256_train.json')
    assert all(sha(ROOT/name)==value for name,value in frozen_science.items())
    destination=OUT/'diagnostics';destination.mkdir(exist_ok=True)
    pd.DataFrame(MODEL_ROWS).to_csv(destination/'independent_model_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(guard_rows).to_csv(destination/'independent_inner_guards.csv',index=False,encoding='utf-8-sig')
    report=dict(verified=True,audit_code_sha256=sha(__file__),sources_sha256=SOURCES,
        no_new_fit=True,no_GAN_fit=True,no_old_test_target_parse=True,no_old_test_scoring=True,
        inner_model_reload_count=10,outer_model_reload_count=108,outer_source_model_reload_count=36,
        model_predictions_and_components_max_abs_error=predictions_max,metrics_max_abs_error=metrics_max,
        concentration_bins_verified=540,concentration_bins_max_abs_error=bin_max,
        old_inner_MSE_control_metric_max_abs_error=old_controls_max,
        actual_inner_regressor_fits=12,actual_inner_real_only_gate_fits=3,actual_outer_quantile_fits=30,new_outer_gate_fits=0,
        inner_selection_reconstructed=decisions,all_four_data_arms_share_one_frozen_decision_per_fold=True,
        training_selected_model_and_predictions_exact_alias_count=selection_alias_count,
        only_HGB_loss_and_quantile_changed=True,base_and_gate_preserved=True,source_control_models_unchanged=True,
        inner_gates_fit_real_prefix_and_shared_within_pairs=True,
        year2019_gate_helper_scope='tail fit reused from blend reference; final route-specific base/gate hashes checked separately',
        estimator_equality_scope='recursive value fingerprint including named tree-node fields, bin thresholds, baseline and all Python state; no ndarray padding/stride identity',
        fitted_vs_reloaded_joblib_hash_note='Fresh HGB joblib hashes can change on roundtrip due to structured-node padding; fit-time before/after records and independently reloaded semantic model equality used instead.',
        real_tail_weights='flat_8 on real targets>75; mean one within real group',synthetic_per_row_weight=.25,
        weights_inputs_and_history_sources_exact=True,old_source_MSE_predictions_exactly_reproduced=True,
        real_only_displayed_three_seeds_but_unique_model_per_fold=1,
        first_phase_immutable_files_verified=len(first_sources),old_scientific_code_verified=frozen_science,
        source_csv_matches_prefit_frozen_SHA=True,no_outer_or_B_used_for_selection=True,
        limitations=['Fixed q75 rejection is an inner outcome, not a GAN physical qualification failure.',
            'Weighted q75 does not guarantee unweighted mean calibration or 50/50 residual signs.',
            'Reused annual inner/outer periods remain exploratory, not a new blind test.'])
    (OUT/'integrity_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({key:report[key] for key in ['verified','inner_model_reload_count','outer_model_reload_count',
        'model_predictions_and_components_max_abs_error','metrics_max_abs_error','concentration_bins_max_abs_error',
        'actual_outer_quantile_fits','inner_selection_reconstructed','first_phase_immutable_files_verified']},ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(4):
        run()
