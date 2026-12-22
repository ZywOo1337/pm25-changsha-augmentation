"""Independent inference-only audit of the fixed risk-shrinkage experiment.

Does not import the new runner or reuse its prediction/metric/selection helpers.
All saved estimates are reconstructed from the older source estimators.
"""
from pathlib import Path
import ast
import hashlib
import json
import traceback

import run_experiment  # initialize sklearn/OpenMP before source checkpoints
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/risk_shrink_quantile_20261015'
Q = ROOT / 'outputs/quantile_tail_optimization_20261014'
HIGH = ROOT / 'outputs/high_concentration_optimization_20261014'
RESIDUAL = ROOT / 'outputs/residual_calibration_20261015'
OLD = ROOT / 'outputs/class_consistency_20261013'
DATA = ROOT / 'data/supplied_data.csv'
PRIMITIVES = ['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP']
HISTORY = ['PM25_lag1','PM25_lag2','PM25_lag3','PM25_past_mean3','PM25_past_mean7','PM25_past_std7']
NAMES = PRIMITIVES[1:] + ['WS','DI','RI_proxy'] + HISTORY
FOLDS = {'main': ['2022-02-28','2023-08-31',[2020,2021]],
         'historical_2020': ['2020-02-29','2021-02-28',[2018,2019]],
         'historical_2021': ['2021-02-28','2022-02-28',[2019,2020]]}
SEEDS = [42,2026,3407]
ARMS = ['real_only','bootstrap','parent_epoch100']
FIXED = ['squared_error','quantile_0p75','risk_power1','risk_power2']
SOURCES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest
    SOURCES[str(path)] = digest
    return path


def read(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(track(path), float_precision='round_trip')


def load(path):
    return joblib.load(track(path))


def semantic_hash(value):
    """Hash named ndarray fields, excluding meaningless C-struct padding."""
    digest = hashlib.sha256()
    def append(v):
        digest.update((type(v).__module__+'.'+type(v).__qualname__).encode())
        if isinstance(v, np.ndarray):
            digest.update(str(v.shape).encode())
            if v.dtype.names:
                for name in v.dtype.names:
                    digest.update(name.encode()); append(v[name])
            elif v.dtype.hasobject:
                for item in v.flat: append(item)
            else:
                digest.update(v.dtype.str.encode()); digest.update(np.ascontiguousarray(v).tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=str): append(key); append(v[key])
        elif isinstance(v, (list, tuple)):
            digest.update(str(len(v)).encode())
            for item in v: append(item)
        elif isinstance(v, (str, int, float, bool, type(None), np.generic)):
            digest.update(repr(v).encode())
        elif hasattr(v, '__dict__'):
            append(vars(v))
        else:
            digest.update(b'no-python-state')
    append(value)
    return digest.hexdigest()


def difference(expected, observed, label, tolerance=1e-10):
    expected, observed = np.asarray(expected), np.asarray(observed)
    assert expected.shape == observed.shape, (label, expected.shape, observed.shape)
    assert np.isfinite(expected).all() and np.isfinite(observed).all(), label
    maximum = float(np.max(np.abs(expected-observed))) if expected.size else 0.
    assert maximum <= tolerance, (label, maximum)
    return maximum


def metric_difference(expected, row):
    assert all(key in row for key in expected), set(expected)-set(row)
    maximum = 0.
    for key, value in expected.items():
        if value is None:
            assert pd.isna(row[key]), key
        else:
            maximum = max(maximum, difference([value], [row[key]], key))
    return maximum


def metrics(y, p):
    e = p-y; high = y>75; predhigh = p>75
    tp=int((high&predhigh).sum()); fp=int((~high&predhigh).sum()); fn=int((high&~predhigh).sum())
    sse=float(e@e); sst=float((y-y.mean())@(y-y.mean()))
    result=dict(n=len(y), n_pollution=int(high.sum()), rmse_all=float(np.sqrt(np.mean(e*e))),
                mae=float(np.mean(abs(e))), r2=float(1-sse/sst), bias_all=float(e.mean()),
                n_negative_prediction=int((p<0).sum()), largest_5_error_SSE_fraction=float(np.sort(e*e)[-5:].sum()/sse),
                pollution_precision=tp/(tp+fp) if tp+fp else 0., pollution_recall=tp/(tp+fn) if tp+fn else 0.,
                pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                peak_observed=float(y[np.argmax(y)]), peak_prediction=float(p[np.argmax(y)]))
    for label, mask in [('pollution', high),('clean', y<=75),('gt115', y>115),('gt150', y>150)]:
        r = e[mask]
        if label != 'pollution': result['n_'+label]=int(mask.sum())
        result['rmse_'+label]=float(np.sqrt(np.mean(r*r))) if len(r) else None
        result['mae_'+label]=float(np.mean(abs(r))) if len(r) else None
        result['bias_'+label]=float(r.mean()) if len(r) else None
        if label != 'clean':
            result['below_fraction_'+label]=float(np.mean(r<0)) if len(r) else None
            result['above_fraction_'+label]=float(np.mean(r>0)) if len(r) else None
            result['sign_imbalance_'+label]=abs(float(np.mean(r<0))-float(np.mean(r>0))) if len(r) else None
            result['median_error_'+label]=float(np.median(r)) if len(r) else None
    return result


def data_prefix(end):
    track(DATA)
    dates = pd.to_datetime(pd.read_csv(DATA,usecols=['Date']).Date.astype(str), format='%Y%m%d')
    assert dates.is_monotonic_increasing
    frame = pd.read_csv(DATA,nrows=int(dates.le(end).sum()),float_precision='round_trip')
    frame['date']=pd.to_datetime(frame.Date.astype(str),format='%Y%m%d')
    assert frame.date.max()==pd.Timestamp(end)
    assert frame.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    frame['RH']=frame.RH.clip(0,100)
    frame['WS']=np.hypot(frame.U10,frame.V10)
    frame['DI']=frame.BLH*frame.WS
    frame['RI_proxy']=frame.NO2+frame.MDA8
    shifted=frame.PM25.shift(1)
    frame['PM25_lag1']=shifted
    frame['PM25_lag2']=frame.PM25.shift(2)
    frame['PM25_lag3']=frame.PM25.shift(3)
    frame['PM25_past_mean3']=shifted.rolling(3,min_periods=3).mean()
    frame['PM25_past_mean7']=shifted.rolling(7,min_periods=7).mean()
    frame['PM25_past_std7']=shifted.rolling(7,min_periods=7).std(ddof=0)
    return frame


def source_prediction(model, x):
    assert model.feature_names==NAMES
    base=model.base.predict(x)
    tail=model.tail.predict(x)
    if model.spec['mode']=='gate': fraction=model.gate.predict_proba(x)[:,1]**model.spec['power']
    elif model.spec['mode']=='blend': fraction=np.full(len(x),model.spec['alpha'])
    else: raise AssertionError(model.spec)
    result=base+fraction*(tail-base)
    difference(result,model.predict(x),'source formula')
    return result


def frozen_risk(kind, identifier, train):
    if kind=='inner' or identifier=='historical_2020':
        year=int(identifier) if kind=='inner' else 2020
        manifest=read(RESIDUAL/'oof_manifest.json')
        row,=[r for r in manifest if r['year']==year]
        assert row['train_end']==str(train.date.max().date())
        assert row['n_train']==len(train)
        assert row['holdout_start']==f'{year}-03-01'
        assert pd.Timestamp(row['train_end'])<pd.Timestamp(row['holdout_start'])
        path=RESIDUAL/'oof'/f'year_{year}'/'risk.joblib'
        risk=load(path)
        if year>=2019:
            gate_path=Q/'inner'/f'year_{year}'/'gate_flat_8_p1'/'squared_error'/'predictor.joblib'
            assert semantic_hash(load(gate_path)['model'].gate)==semantic_hash(risk)
        else:
            # This one additional real-prefix classifier was fitted in the older
            # residual experiment and is only read in the current experiment.
            assert year==2018 and row['new_risk_gate_fits']==1
    else:
        path=Q/f'fold_{identifier}'/'seed_42'/'real_only'/'squared_error'/'predictor.joblib'
        risk=load(path)['model'].gate
        rows=read(Q/'outer_pairing_audits.json')
        row,=[r for r in rows if r['fold']==identifier and r['seed']==42 and r['arm']=='real_only']
        assert row['n_real']==len(train) and row['n_generated']==0
    assert isinstance(risk,HistGradientBoostingClassifier)
    assert risk.n_features_in_==26 and risk.random_state==42
    assert not risk.early_stopping and risk.class_weight is None
    assert np.array_equal(risk.classes_,[0,1])
    prevalence=float((train.PM25.to_numpy()>75).mean())
    # The unweighted HGB classifier starts at the real empirical log odds.
    # This excludes class-weighted/rebalanced synthetic frequency baselines.
    difference(np.ravel(risk._baseline_prediction),[np.log(prevalence/(1-prevalence))],'natural frequency baseline')
    return risk,path,dict(train_end=str(train.date.max().date()),n_real=len(train),
                          natural_high_fraction=prevalence,risk_semantic_sha256=semantic_hash(risk))


def pair_checks(folder, source_mse, source_q, risk, frame):
    pair=load(folder/'frozen_pair.joblib')
    mse=load(source_mse/'predictor.joblib')['model']
    quantile=load(source_q/'predictor.joblib')['model']
    assert pair.feature_names==mse.feature_names==quantile.feature_names==NAMES
    for name, expected in [('mse',mse),('quantile',quantile),('risk',risk)]:
        assert semantic_hash(getattr(pair,name))==semantic_hash(expected),(folder,name)
    assert mse.spec==quantile.spec
    assert semantic_hash(mse.base)==semantic_hash(quantile.base)
    assert semantic_hash(mse.gate)==semantic_hash(quantile.gate)
    old,new=mse.tail.get_params(),quantile.tail.get_params()
    assert [k for k in sorted(old) if old[k]!=new[k]]==['loss','quantile']
    assert old['loss']=='squared_error' and new['loss']=='quantile' and new['quantile']==.75
    x=frame[NAMES].to_numpy(float); y=frame.PM25.to_numpy(float)
    p=source_prediction(mse,x); pq=source_prediction(quantile,x)
    scores=risk.predict_proba(x)[:,1]
    assert np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all()
    maximum=0.
    for expected,source in [(p,source_mse),(pq,source_q)]:
        saved=csv(source/'predictions.csv')
        assert saved.date.tolist()==frame.date.dt.strftime('%Y-%m-%d').tolist()
        difference(y,saved.observed_pm25.to_numpy(),'older observation identity',0)
        maximum=max(maximum,difference(expected,saved.predicted_pm25.to_numpy(),'older prediction identity'))
    policies={'squared_error':p,'quantile_0p75':pq}
    bound_violation=0.
    for k in [1,2]:
        expected=p+np.power(scores,k)*(pq-p)
        policies[f'risk_power{k}']=expected
        maximum=max(maximum,difference(expected,pair.predict(x,k),'serialized pair wrapper'))
        bound_violation=max(bound_violation,float(np.maximum(np.minimum(p,pq)-expected,0).max()),
                            float(np.maximum(expected-np.maximum(p,pq),0).max()))
    assert bound_violation<=1e-10
    for expected,actual in zip((p,pq,scores),pair.predict_components(x)):
        maximum=max(maximum,difference(expected,actual,'serialized components'))
    return policies,scores,maximum,bound_violation,mse


def saved_prediction(folder, frame, policies, scores, selected):
    saved=csv(folder/'predictions.csv')
    policy=read(folder/'policy.json')
    assert policy==dict(selected=selected,new_fits=0,prediction_clipping=False,
                       power=int(selected[-1]) if selected.startswith('risk_power') else None)
    assert saved.date.tolist()==frame.date.dt.strftime('%Y-%m-%d').tolist()
    values=dict(observed_pm25=frame.PM25.to_numpy(float),predicted_pm25=policies[selected],
                original_prediction=policies['squared_error'],quantile_prediction=policies['quantile_0p75'],
                risk_score=scores,correction=policies[selected]-policies['squared_error'])
    return max(difference(value,saved[key].to_numpy(),str(folder)+'/'+key) for key,value in values.items())


def forbid_fit(*args,**kwargs):
    raise AssertionError('Auditor permits inference only')


def run():
    assert (OUT/'experiment_complete.json').exists(),'Experiment is not complete'
    done=read(OUT/'experiment_complete.json')
    protocol=read(OUT/'protocol_before_fitting.json')
    frozen=read(OUT/'inner_selection_frozen.json')
    assert protocol['formula']=='p_mse + r**k * (p_q75-p_mse)'
    assert protocol['fixed_powers']==[1,2] and protocol['selectable']==FIXED[2:]
    assert protocol['reference_controls']==FIXED[:2] and protocol['quantile']==.75
    assert protocol['folds']==FOLDS and protocol['seeds']==SEEDS and protocol['arms']==ARMS
    assert protocol['no_fits'] and protocol['no_test_scoring'] and protocol['no_outer_selection']
    assert not protocol['prediction_clipping'] and protocol['both_inner_years_required']
    guards=dict(high_ratio_max=.95,absolute_bias_ratio_max=.90,all_ratio_max=1.05,
                clean_ratio_max=1.10,sign_imbalance_change_max=1e-12)
    assert protocol['annual_guards']==guards
    old_guard=read(Q/'protocol_before_fitting.json')['protocol']['guards_each_annual_window']
    assert [old_guard[k] for k in ['high_rmse_ratio_max','high_absolute_bias_ratio_max','overall_rmse_ratio_max','clean_rmse_ratio_max']]==[.95,.90,1.05,1.10]
    assert old_guard['sign_imbalance_not_worse']
    for label,filename in [('protocol_sha256','protocol_before_fitting.json'),
                           ('inner_metrics_sha256','inner_metrics.csv'),('inner_comparisons_sha256','inner_comparisons.csv')]:
        assert frozen[label]==sha(OUT/filename)
    assert frozen['no_outer_data_used']
    initial=read(OUT/'source_integrity_before.json')
    middle=read(OUT/'source_integrity_inner.json')
    final=read(OUT/'source_integrity_after.json')
    assert middle['unchanged'] and final['unchanged']
    for mapping in [initial,middle['source_sha256'],final['source_sha256']]:
        for path,digest in mapping.items(): assert sha(path)==digest,path
    for path,digest in initial.items(): assert final['source_sha256'][path]==digest
    for name in ['run_risk_shrink_quantile_20261015.py','risk_shrink_quantile_models.py',
                 'run_quantile_tail_optimization.py','run_high_concentration_optimization.py','high_concentration_models.py']:
        assert sha(ROOT/name)==sha(OUT/'code_snapshot'/name)
    for name in ['run_risk_shrink_quantile_20261015.py','risk_shrink_quantile_models.py']:
        tree=ast.parse(track(ROOT/name).read_text(encoding='utf-8'))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['fit','partial_fit','fit_transform']]
        assert not calls,(name,[n.lineno for n in calls])
    log=[json.loads(line) for line in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    event_names=[row['event'] for row in log]
    assert event_names.count('selection_frozen')==1 and event_names.count('outer_arm_completed')==27
    assert event_names.index('selection_frozen')<event_names.index('outer_arm_completed')
    assert all(row.get('new_fits',0)==0 for row in log)
    expected_done=dict(actual_new_model_fits=0,new_GAN_fits=0,new_regressor_fits=0,new_risk_fits=0,
                       policies_evaluated=2,inner_metric_rows=20,outer_prediction_rows=135,outer_bin_rows=675,
                       no_test_scoring=True,old_incumbents_replaced=False,only_training_inner_selection=True)
    assert done['completed'] and all(done[k]==v for k,v in expected_done.items())
    specs={fold:r['environment_history_26']['guarded']['spec'] for fold,r in read(HIGH/'inner_selection_frozen.json')['decisions'].items()}
    needed={}
    for fold,(_,_,years) in FOLDS.items():
        for year in years: needed.setdefault(year,{})[specs[fold]['id']]=specs[fold]
    inner_data=data_prefix('2022-02-28')
    inner=csv(OUT/'inner_metrics.csv'); comparisons=csv(OUT/'inner_comparisons.csv')
    inner_audits=read(OUT/'inner_pairing_audits.json')
    assert len(inner)==20 and len(inner_audits)==5 and len(comparisons)==12
    inner_map={}; model_checks=[]; risk_checks=[]
    pred_error=metric_error=bin_error=risk_bin_error=bound_error=0.
    for year,routes in sorted(needed.items()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        frame=inner_data.loc[inner_data.date.between(start,end)]
        train=inner_data.iloc[7:].loc[inner_data.iloc[7:].date.lt(start)]
        risk,path,provenance=frozen_risk('inner',year,train)
        risk_checks.append(dict(stage='inner',year=year,path=str(path),**provenance))
        for sid,spec in routes.items():
            folder=OUT/'inner'/f'year_{year}'/sid
            oldfolder=Q/'inner'/f'year_{year}'/sid
            policies,scores,pe,be,mse=pair_checks(folder,oldfolder/'squared_error',oldfolder/'quantile_0p75',risk,frame)
            assert mse.spec==spec
            audit,=[r for r in inner_audits if r['year']==year and r['spec_id']==sid]
            assert Path(audit['risk_source']).resolve()==path.resolve() and audit['new_fits']==0
            assert audit['risk_provenance']['train_end']==str(train.date.max().date())
            pred_error=max(pred_error,pe);bound_error=max(bound_error,be)
            for method in FIXED:
                pred_error=max(pred_error,saved_prediction(folder/method,frame,policies,scores,method))
                result=metrics(frame.PM25.to_numpy(),policies[method])
                row=inner.loc[inner.year.eq(year)&inner.spec_id.eq(sid)&inner.objective.eq(method)]
                assert len(row)==1
                metric_error=max(metric_error,metric_difference(result,row.iloc[0]))
                inner_map[(year,sid,method)]=result
            model_checks.append(dict(stage='inner',year=year,spec_id=sid,source_estimators_exact=True,
                                     risk_prefix_ends_before_holdout=True,prediction_max_error=pe,bound_violation=be))
    decisions=[]
    for fold,(_,_,years) in FOLDS.items():
        sid=specs[fold]['id'];eligible=[]
        for method in FIXED[2:]:
            passes=[];rank=[]
            for year in years:
                old=inner_map[(year,sid,'squared_error')];new=inner_map[(year,sid,method)]
                ratios=dict(high_ratio=new['rmse_pollution']/old['rmse_pollution'],
                            bias_ratio=abs(new['bias_pollution'])/max(abs(old['bias_pollution']),1e-8),
                            all_ratio=new['rmse_all']/old['rmse_all'], clean_ratio=new['rmse_clean']/old['rmse_clean'],
                            sign_change=new['sign_imbalance_pollution']-old['sign_imbalance_pollution'])
                near=abs(old['bias_pollution'])<1
                bias_ok=abs(new['bias_pollution'])<=abs(old['bias_pollution']) if near else ratios['bias_ratio']<=.9
                accepted=bool(ratios['high_ratio']<=.95 and bias_ok and ratios['all_ratio']<=1.05
                              and ratios['clean_ratio']<=1.10 and ratios['sign_change']<=1e-12)
                row=comparisons.loc[comparisons.fold.eq(fold)&comparisons.year.eq(year)&comparisons.method.eq(method)]
                assert len(row)==1
                assert bool(row.iloc[0].passed)==accepted and bool(row.iloc[0].near_zero_bias)==near
                assert bool(row.iloc[0].absolute_bias_pass)==bool(bias_ok)
                metric_error=max(metric_error,metric_difference(ratios,row.iloc[0]))
                passes.append(accepted);rank.append(.6*ratios['high_ratio']+.3*ratios['bias_ratio']+.1*ratios['all_ratio'])
            if all(passes):eligible.append([float(np.mean(rank)),method])
        chosen=min(eligible)[1] if eligible else 'squared_error'
        decision=frozen['decisions'][fold]
        assert decision['selected']==chosen and decision['eligible']==eligible
        assert decision['spec']==specs[fold] and decision['inner_years']==years
        assert decision['fallback']==(not bool(eligible))
        decisions.append(dict(fold=fold,selected=chosen,eligible=eligible,independently_reconstructed=True))
    # No outer metric is read until all training-prefix decisions are reproduced.
    data=data_prefix('2023-08-31')
    outer=csv(OUT/'validation_metrics.csv');bins=csv(OUT/'concentration_bin_metrics.csv')
    risk_bins=csv(OUT/'risk_bin_diagnostics.csv');audits=read(OUT/'outer_pairing_audits.json')
    assert len(outer)==135 and len(bins)==len(risk_bins)==675 and len(audits)==27
    real_models={};common_risk={};selected_error=0.;peak_bounds=[]
    for fold,(end,val_end,_) in FOLDS.items():
        frame=data.loc[data.date.gt(end)&data.date.le(val_end)]
        y=frame.PM25.to_numpy();train=data.iloc[7:].loc[data.iloc[7:].date.le(end)]
        inventory=csv(OLD/f'fold_{fold}'/'eligible_training_clusters.csv')
        assert np.array_equal(inventory.endpoint_id.to_numpy(),train.index.to_numpy())
        risk,path,provenance=frozen_risk('outer',fold,train)
        risk_checks.append(dict(stage='outer',fold=fold,path=str(path),**provenance))
        for seed in SEEDS:
            for arm in ARMS:
                folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm
                oldfolder=Q/f'fold_{fold}'/f'seed_{seed}'/arm
                policies,scores,pe,be,mse=pair_checks(folder,oldfolder/'squared_error',oldfolder/'quantile_0p75',risk,frame)
                assert mse.spec==specs[fold]
                if fold in common_risk: difference(scores,common_risk[fold],'shared natural risk across all arms/seeds',0)
                else: common_risk[fold]=scores
                audit,=[r for r in audits if r['fold']==fold and r['seed']==seed and r['arm']==arm]
                assert Path(audit['risk_source']).resolve()==path.resolve() and audit['new_fits']==0
                assert audit['risk_provenance']['train_end']==end
                if arm=='real_only':
                    signature=semantic_hash(load(folder/'frozen_pair.joblib'))
                    if fold in real_models: assert signature==real_models[fold]
                    else: real_models[fold]=signature
                pred_error=max(pred_error,pe);bound_error=max(bound_error,be)
                for objective in FIXED+['training_selected']:
                    chosen=frozen['decisions'][fold]['selected'] if objective=='training_selected' else objective
                    p=policies[chosen]
                    pred_error=max(pred_error,saved_prediction(folder/objective,frame,policies,scores,chosen))
                    row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(row)==1 and row.iloc[0].selected==chosen
                    assert row.iloc[0].peak_date==str(frame.iloc[np.argmax(y)].date.date())
                    metric_error=max(metric_error,metric_difference(metrics(y,p),row.iloc[0]))
                    if objective=='training_selected':
                        stored=csv(folder/objective/'predictions.csv').predicted_pm25.to_numpy()
                        selected_error=max(selected_error,difference(stored,policies[chosen],'selected alias',0))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        e=p[(y>lo)&(y<=hi)]-y[(y>lo)&(y<=hi)]
                        values=dict(n=len(e),rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                                    bias=float(e.mean()) if len(e) else None,below_fraction=float(np.mean(e<0)) if len(e) else None)
                        row=bins.loc[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)&bins.bin_index.eq(index)]
                        assert len(row)==1
                        bin_error=max(bin_error,metric_difference(values,row.iloc[0]))
                    for index in range(5):
                        # Match fixed half-open bins [0,.2), ..., [.8,1].
                        mask=(scores>=index*.2)&((scores<(index+1)*.2) if index<4 else (scores<=1))
                        e=p[mask]-y[mask]
                        values=dict(n=int(mask.sum()),mean_score=float(scores[mask].mean()) if mask.any() else None,
                                    high_fraction=float((y[mask]>75).mean()) if mask.any() else None,
                                    rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,
                                    mean_abs_correction=float(abs(p[mask]-policies['squared_error'][mask]).mean()) if mask.any() else None)
                        row=risk_bins.loc[risk_bins.fold.eq(fold)&risk_bins.seed.eq(seed)&risk_bins.arm.eq(arm)&risk_bins.objective.eq(objective)&risk_bins.risk_bin.eq(index)]
                        assert len(row)==1
                        risk_bin_error=max(risk_bin_error,metric_difference(values,row.iloc[0]))
                j=np.argmax(y)
                peak_bounds.append(dict(fold=fold,seed=seed,arm=arm,observed=float(y[j]),
                                        mse=float(policies['squared_error'][j]),q75=float(policies['quantile_0p75'][j]),
                                        risk=float(scores[j]),k1=float(policies['risk_power1'][j]),k2=float(policies['risk_power2'][j])))
                model_checks.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,
                                         source_estimators_exact=True,prediction_max_error=pe,bound_violation=be))
    assert all(sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',actual_new_model_fits=0,new_model_fits_by_audit=0,
                new_GAN_fits=0,new_regressor_fits=0,new_risk_fits=0,inner_metric_rows=20,
                outer_prediction_rows=135,outer_bin_rows=675,risk_bin_rows=675,
                older_MSE_q75_risk_estimators_reused_exactly=True,
                risk_classifiers_real_natural_frequency_prefixes_verified=True,
                common_risk_across_all_arms_and_seeds=True,
                convex_combination_bound_max_violation=bound_error,
                saved_prediction_max_abs_difference=pred_error,metric_max_abs_difference=metric_error,
                concentration_bin_max_abs_difference=bin_error,risk_bin_max_abs_difference=risk_bin_error,
                selected_alias_max_abs_difference=selected_error,
                all_training_only_guards_reconstructed=True,decisions=decisions,
                original_q75_guards_unchanged=True,selection_precedes_outer_inference=True,
                no_test_target_columns_after_20230831_parsed=True,no_prediction_clipping=True,
                no_incumbent_replacement=True,existing_validation_is_exploratory=True,
                real_only_displayed_seed_slots_reuse_one_actual_model=True,
                source_files_and_code_snapshots_unchanged=True,
                risk_source_checks=risk_checks,model_checks=model_checks,peak_bounds=peak_bounds,
                auditor_script_sha256=sha(__file__),source_sha256=SOURCES)
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','risk_source_checks','model_checks','peak_bounds']},ensure_ascii=False,indent=2))
    return result


if __name__=='__main__':
    HistGradientBoostingRegressor.fit=forbid_fit
    HistGradientBoostingClassifier.fit=forbid_fit
    try:
        with threadpool_limits(4): run()
    except Exception:
        (OUT/'integrity_audit_failed.txt').write_text(traceback.format_exc(),encoding='utf-8')
        raise
