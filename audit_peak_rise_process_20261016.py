"""Independent zero-fit verification of rising-input/quantile/routing factors.

The fitting runner is never imported. Saved frozen source arrays, estimator
state, bin thresholds, weighted pinball baselines and first-five leaf equations
are checked directly. Existing source files are read only.
"""
from pathlib import Path
import json
import traceback
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
from threadpoolctl import threadpool_limits
import audit_rise_amplitude_20261015 as core
import audit_process_phase_20261015 as process

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/peak_rise_process_20261016'
SOURCE = ROOT/'outputs/density_rise_20261015'
ORIGINAL = ROOT/'outputs/class_consistency_20261013'
NAMES = list(process.NAMES)
BASE = list(core.NAMES)
LAG = BASE.index('PM25_lag1')
FOLDS = {'main': ('2022-02-28','2023-08-31',[2020,2021]),
         'historical_2020': ('2020-02-29','2021-02-28',[2018,2019]),
         'historical_2021': ('2021-02-28','2022-02-28',[2019,2020])}
CELLS = {'rise_q75_26':(.75,26), 'rise_q75_38':(.75,38),
         'rise_q90_26':(.90,26), 'rise_q90_38':(.90,38)}
NEW = ['rise_q75_38','rise_q90_26','rise_q90_38']
CASES = {f'{cell}_{route}':(cell,route) for cell in CELLS for route in ('soft','hard')}
FIXED = ['original_hgb', *CASES]
SOURCES = {}
core.SOURCES = SOURCES
process.SOURCES = SOURCES
FIT_CHECKS = []
PREDICTION_CHECKS = []


def track(path):
    path = Path(path).resolve()
    digest = core.sha(path)
    assert str(path) not in SOURCES or SOURCES[str(path)] == digest, path
    SOURCES[str(path)] = digest
    return path


def js(path):
    return json.loads(track(path).read_text(encoding='utf-8'))


def csv(path):
    return pd.read_csv(track(path),float_precision='round_trip')


def load(path):
    return joblib.load(track(path))


def npz(path):
    with np.load(track(path),allow_pickle=False) as data:
        return {k:data[k].copy() for k in data.files}


def same(a,b,tol=0.):
    return core.same(a,b,tol)


def check_bins(model,x):
    assert model.n_features_in_ == x.shape[1]
    assert len(model._bin_mapper.bin_thresholds_) == x.shape[1]
    maximum = 0.
    for column,stored in zip(x.T,model._bin_mapper.bin_thresholds_):
        column=np.sort(column);distinct=np.unique(column).astype(float)
        expected=(distinct[:-1]+distinct[1:])*.5 if len(distinct)<=model.max_bins else np.percentile(
            column,np.linspace(0,100,model.max_bins+1)[1:-1],method='midpoint')
        maximum=max(maximum,same(stored,expected))
    return maximum


def quantile(values,weights,q):
    order=np.argsort(values)
    cdf=np.cumsum(weights[order])
    index=min(int(np.searchsorted(cdf,q*cdf[-1])),len(order)-1)
    return float(values[order[index]])


def check_pinball_leaves(model,x,target,weight):
    """Pinball residual line search; quantile follows .75 OR .90.

    L2 affects split building but is absent from the installed sklearn
    unregularized pinball leaf update. This verification performs no fitting.
    """
    raw=np.full(len(target),float(model._baseline_prediction.ravel()[0]))
    maximum=0.;leaves=0
    for trees in model._predictors[:5]:
        assert len(trees)==1
        nodes=trees[0].nodes;step=np.empty(len(target));stack=[(0,np.arange(len(target)))]
        while stack:
            index,ids=stack.pop();node=nodes[index]
            assert int(node['count'])==len(ids) and node['is_categorical']==0
            if node['is_leaf']:
                expected=model.learning_rate*quantile(target[ids]-raw[ids],weight[ids],model.quantile)
                actual=float(node['value']);error=abs(actual-expected)
                assert error<=2e-10*max(1.,abs(expected)),(index,error,expected,actual)
                maximum=max(maximum,error);leaves+=1;step[ids]=actual
            else:
                mask=x[ids,int(node['feature_idx'])]<=node['num_threshold']
                stack.extend([(int(node['left']),ids[mask]),(int(node['right']),ids[~mask])])
        raw+=step
    return maximum,leaves


def check_source_arrays(path,real,extra,cutoff):
    source=npz(path)
    frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
    assert frame.context_date.le(cutoff).all()
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    delta=y-frame.PM25_lag1.to_numpy(float);rise=delta>0
    raw=np.where(real.PM25.to_numpy(float)>75,8.,1.)
    weight=np.r_[raw/raw.mean(),np.full(len(frame)-len(real),.25)]
    for key,value in dict(context_id=frame.context_id.to_numpy(int),full_x26=x[:,:26],
        full_x38=x,full_y=y,full_delta=delta,rise_mask=rise,original_full_weights=weight).items():
        same(source[key],value)
    changed=source['changed_full_weights']
    high_rise=(np.arange(len(frame))<len(real))&(y>75)&rise
    same(changed[~high_rise],weight[~high_rise])
    same(changed[high_rise].sum(),weight[high_rise].sum(),1e-10)
    same(source['rise_weights'],changed[rise])
    assert (changed>0).all() and (changed[len(real):]==.25).all()
    # Source density integrity already audited. Its original array SHA plus
    # exact copied NPZ forbids recomputing density or using outer target data.
    return source


def frozen_hashes(source):
    phase=source.reference
    amplitude=phase.reference
    return dict(source_density_rise=joblib.hash(source.rise),
        whole_source_density=joblib.hash(source),
        process_classifier=joblib.hash(phase.classifier),
        old_phase_classifier=joblib.hash(amplitude.phase_tail.classifier),
        q75_rise=joblib.hash(amplitude.phase_tail.rise),
        nonrise=joblib.hash(amplitude.phase_tail.nonrise),
        original_base=joblib.hash(amplitude.original.base),
        original_pollution_gate=joblib.hash(amplitude.original.gate),
        original_tail=joblib.hash(amplitude.original.tail),
        original_spec=joblib.hash(amplitude.spec),whole_reference=joblib.hash(phase))


def check_fits(folder,source_folder,real,extra,cutoff,seed,reference):
    source_path=source_folder/'density_y_delta_q75_fit_arrays.npz'
    arrays=check_source_arrays(source_path,real,extra,cutoff)
    copied=npz(folder/'source_fit_arrays.npz')
    assert set(copied)==set(arrays)
    for key in arrays:same(copied[key],arrays[key])
    assert core.sha(folder/'source_fit_arrays.npz')==core.sha(source_path)
    shared=js(folder/'training_audit.json')
    assert Path(shared['source_npz_path']).resolve()==source_path.resolve()
    assert shared['source_npz_sha256']==core.sha(source_path)
    assert shared['frozen_hashes']==frozen_hashes(reference)
    assert shared['train_end']==cutoff and shared['fit_seed']==seed
    assert not shared['density_or_weight_recomputed']
    assert shared['n_real']==len(real) and shared['n_generated']==(0 if extra is None else len(extra))
    for key,value in arrays.items():assert shared['full_array_sha256'][key]==core.array_sha(value)
    mask=arrays['rise_mask'];target=arrays['full_delta'][mask]
    weight=arrays['changed_full_weights'][mask]
    models={}
    for cell in NEW:
        q,dimension=CELLS[cell]
        xx=arrays['full_x38'][mask,:dimension]
        audit=js(folder/f'{cell}_fit_audit.json')
        model=load(folder/f'{cell}.joblib')
        assert type(model) is HistGradientBoostingRegressor
        parameters=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,
            min_samples_leaf=20,l2_regularization=1.,early_stopping=False,
            loss='quantile',quantile=q,random_state=seed)
        for key,value in parameters.items():assert model.get_params()[key]==value,(cell,key)
        assert model.n_features_in_==dimension and model.n_iter_==200
        assert len(model._predictors)==200 and not model.do_early_stopping_ and not model.warm_start
        assert audit['kind']==cell and audit['dimension']==dimension and audit['quantile']==q
        assert audit['parameters']==parameters and audit['feature_names']==NAMES[:dimension]
        assert audit['fit_seed']==seed and audit['n_train']==len(target)
        for key,value in [('fit_X',xx),('fit_y',target),('fit_weight',weight)]:
            assert audit[key+'_sha256']==core.array_sha(value),(cell,key)
        same(audit['fit_weight_sum'],weight.sum())
        assert audit['full_weights_sha256']==core.array_sha(arrays['changed_full_weights'])
        baseline_error=same(model._baseline_prediction.ravel()[0],quantile(target,weight,q),1e-10)
        bin_error=check_bins(model,xx)
        leaf_error,leaves=check_pinball_leaves(model,xx,target,weight)
        FIT_CHECKS.append(dict(folder=str(folder),cell=cell,quantile=q,dimension=dimension,
            exact_original_source_arrays_weights_and_masks=True,fit_seed=seed,
            weighted_baseline_abs_error=baseline_error,bin_threshold_max_abs_error=bin_error,
            first5_pinball_leaf_max_abs_error=leaf_error,first5_verified_leaves=leaves))
        models[cell]=model
    return models


def expected_predictions(frame,source_parent,rises,mode):
    x=frame[NAMES].to_numpy(float)
    if mode=='original_hgb':
        source=csv(source_parent/'original_hgb/predictions.csv')
        return source,None,None
    cell,route=CASES[mode]
    source=csv(source_parent/'density_y_delta_q75/predictions.csv')
    q,dimension=CELLS[cell]
    learner=load(source_parent/'density_y_delta_q75/predictor.joblib')['model'].rise if cell=='rise_q75_26' else rises[cell]
    raw_up=learner.predict(x[:,:dimension]);up=np.maximum(0.,raw_up)
    probability=source.rise_probability.to_numpy(float)
    phase_weight=probability if route=='soft' else (probability>=.5).astype(float)
    lag=frame.PM25_lag1.to_numpy(float)
    down=source.nonrise_magnitude.to_numpy(float)
    raw_down=source.raw_nonrise_magnitude.to_numpy(float)
    raw=lag+phase_weight*raw_up-(1-phase_weight)*raw_down
    unfloored=lag+phase_weight*up-(1-phase_weight)*down
    tail=np.maximum(0.,unfloored)
    base=source.base_prediction.to_numpy(float)
    prediction=base+source.mixing_fraction.to_numpy(float)*(tail-base)
    values=dict(predicted_pm25=prediction,raw_rise_magnitude=raw_up,rise_magnitude=up,
        rise_probability=probability,phase_weight_used=phase_weight,
        raw_tail_prediction=raw,raw_phase_tail_prediction=raw,
        phase_tail_prediction=tail,tail_prediction=tail,
        predicted_tail_increment=tail-lag,phase_predicted_increment=tail-lag,
        rise_floor_applied=raw_up<0,phase_tail_floor_applied=unfloored<0)
    return source,values,learner


def check_prediction(row,frame,source_parent,rises,mode):
    saved=csv(row['predictions_path']);blob=load(row['model_path']);model=blob['model']
    assert blob['feature_names']==NAMES and blob['source_referenced_not_standalone']
    assert blob['task']=='same_day' and blob['exploratory'] and not blob['formally_adopted']
    assert model.feature_names==NAMES and model.base_names==BASE
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    assert saved.date.tolist()==frame.context_date.tolist()
    same(saved.observed_pm25,y);same(saved.observed_lag1,frame.PM25_lag1)
    actual=model.predict_details(x)
    for key,value in actual.items():same(saved[key],value)
    same(model.predict(x),saved.predicted_pm25)
    source,expected,learner=expected_predictions(frame,source_parent,rises,mode)
    if mode=='original_hgb':
        original=load(source_parent/'original_hgb/predictor.joblib')['model']
        assert core.semantic_hash(model.reference)==core.semantic_hash(original)
        assert model.source_sha256==core.sha(source_parent/'original_hgb/predictor.joblib')
        for key in actual:same(saved[key],source[key])
    else:
        anchor=load(source_parent/'density_y_delta_q75/predictor.joblib')['model']
        assert core.semantic_hash(model.reference)==core.semantic_hash(anchor)
        assert core.semantic_hash(model.rise)==core.semantic_hash(learner)
        cell,route=CASES[mode];q,dimension=CELLS[cell]
        assert model.route==route and model.quantile==q and model.dimension==dimension and model.mode==mode
        assert model.source_sha256==core.sha(source_parent/'density_y_delta_q75/predictor.joblib')
        assert model.rise_sha256==core.sha(model.rise_path)
        for key,value in expected.items():same(saved[key],value)
        for key in ('rise_probability','raw_nonrise_magnitude','nonrise_magnitude',
                    'nonrise_floor_applied','nonrise_upper_applied',
                    'base_prediction','gate_probability','mixing_fraction','original_prediction'):
            same(saved[key],source[key])
        if mode=='rise_q75_26_soft':same(saved.predicted_pm25,source.predicted_pm25)
        same(saved.source_density_raw_rise_magnitude,source.raw_rise_magnitude)
    metrics=core.metrics(y,saved.predicted_pm25.to_numpy(float))
    core.check_numbers({k:v for k,v in metrics.items() if k in row},row)
    PREDICTION_CHECKS.append(dict(model_path=row['model_path'],mode=mode,
        reload_and_independent_soft_hard_formula_exact=True,frozen_reference_and_components_exact=True))
    return saved.predicted_pm25.to_numpy(float),metrics


def rebuild_selection(inner,specs):
    decisions={}
    for fold,(_,_,years) in FOLDS.items():
        comparisons=[]
        for mode in CASES:
            stats=[]
            for year in years:
                pair=inner[inner.year.eq(year)&inner.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                a,b=pair.loc['original_hgb'],pair.loc[mode]
                ob,nb=abs(a.bias_high),abs(b.bias_high)
                stats.append((b.rmse_high/a.rmse_high,b.rmse_all/a.rmse_all,
                    b.rmse_clean/a.rmse_clean,nb/ob if ob>=1 else None,nb<=ob if ob<1 else True))
            mh=float(np.mean([s[0] for s in stats]));ma=float(np.mean([s[1] for s in stats]))
            bs=[s[3] for s in stats if s[3] is not None];mb=float(np.mean(bs)) if bs else 1.
            eligible=bool(max(s[0] for s in stats)<=1.05 and mh<=.98 and max(s[1] for s in stats)<=1.05
                and max(s[2] for s in stats)<=1.10 and (mb<=.95 if bs else True) and all(s[4] for s in stats))
            comparisons.append(dict(mode=mode,eligible=eligible,score=.6*mh+.3*mb+.1*ma))
        candidates=[(r['score'],r['mode']) for r in comparisons if r['eligible']]
        decisions[fold]=min(candidates)[1] if candidates else 'original_hgb'
    return decisions


def main():
    assert OUT.is_dir() and js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(),'Refusing audit overwrite'
    track(__file__)
    protocol=js(OUT/'protocol_before_fitting.json')
    assert protocol['fixed_methods']==FIXED and protocol['selectable_candidates']==list(CASES)
    assert protocol['raw_input_names']==NAMES and protocol['process_rise_input_names']==NAMES
    assert protocol['history_rise_input_names']==BASE
    assert protocol['routing']['threshold']==.5 and not protocol['routing']['threshold_tuned']
    assert not protocol['weight_density_and_G_budget_recomputed']
    assert protocol['expected_actual_fits']['total']==75
    source_integrity=js(SOURCE/'source_integrity_after.json')
    assert source_integrity['unchanged'] and js(SOURCE/'integrity_audit.json')['verified']
    integrity=js(OUT/'source_integrity_after.json');assert integrity['unchanged']
    for path,digest in integrity['source_sha256'].items():
        assert core.sha(path)==digest,path
        track(path)
    for path,digest in js(OUT/'code_snapshot_hashes.json').items():
        assert core.sha(path)==digest and core.sha(OUT/'code_snapshot'/Path(path).name)==digest
    fits=csv(OUT/'fit_counts.csv')
    assert len(fits)==75 and fits.actual_new_rise_fits.eq(1).all()
    assert fits.stage.eq('inner').sum()==12 and fits.stage.eq('outer').sum()==63
    assert len(fits[['stage','key','kind']].drop_duplicates())==75
    for _,group in fits.groupby(['stage','key']):
        assert len(group)==3 and set(group.kind)==set(NEW)
    assert len(fits.folder.unique())==25
    frozen=js(OUT/'inner_selection_frozen.json')
    assert frozen['no_outer_data_used']
    assert frozen['inner_metrics_sha256']==core.sha(OUT/'inner_metrics.csv')
    assert frozen['protocol_sha256']==core.sha(OUT/'protocol_before_fitting.json')
    choices=frozen['decisions'];specs={f:r['spec'] for f,r in choices.items()}
    assert specs==protocol['frozen_specs']
    inner=csv(OUT/'inner_metrics.csv');assert len(inner)==45
    assert set(inner.candidate)==set(FIXED)
    inner_pairings=js(OUT/'inner_pairing_audits.json');assert len(inner_pairings)==5
    # Only training prefixes and inner validation periods are parsed before
    # the candidate selection has been independently reconstructed.
    data=core.load_data('2022-02-28')
    for year in sorted(inner.year.unique()):
        start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        cutoff=str((start-pd.Timedelta(days=1)).date())
        folder=OUT/'inner'/f'year_{year}'
        r0=data.iloc[7:].loc[data.iloc[7:].date.lt(start)]
        v0=data.loc[data.date.between(start,end)]
        real=process.frame38(r0,data,r0.index.to_numpy(int))
        val=process.frame38(v0,data,v0.index.to_numpy(int))
        process.input_file(folder/'real_training_inputs.csv',real,data)
        process.input_file(folder/'validation_inputs.csv',val,data)
        assert core.sha(folder/'real_training_inputs.csv')==core.sha(SOURCE/'inner'/f'year_{year}'/'real_training_inputs.csv')
        group=inner[inner.year.eq(year)]
        source_parent=SOURCE/'inner'/f'year_{year}'
        first_parent=source_parent/group.iloc[0].spec_id
        first=load(first_parent/'density_y_delta_q75/predictor.joblib')['model']
        rises=check_fits(folder/'fitted_rises',source_parent/'fitted_rises',real,None,cutoff,42,first)
        for sid,sub in group.groupby('spec_id',sort=False):
            parent=source_parent/sid
            reference=load(parent/'density_y_delta_q75/predictor.joblib')['model']
            paired=next(p for p in inner_pairings if p['year']==int(year) and p['spec_id']==sid)
            assert paired['frozen_hashes']==frozen_hashes(reference)
            for name in ('source_density_rise','process_classifier','old_phase_classifier','nonrise'):
                assert frozen_hashes(reference)[name]==frozen_hashes(first)[name]
            for row in sub.to_dict('records'):
                assert row['train_end']==cutoff and row['n_train']==len(real)
                check_prediction(row,val,parent,rises,row['candidate'])
        print(f'Inner year {year}: frozen source arrays and three rise learners verified.',flush=True)
    assert len(FIT_CHECKS)==12
    rebuilt=rebuild_selection(inner,specs)
    assert rebuilt=={f:r['selected_candidate'] for f,r in choices.items()}
    print('Independent inner selection reconstructed; outer numeric validation may now be read.',flush=True)
    # Full original-table numeric parsing is explicitly capped before the old
    # 2023-09 onward held-out period. Date inventory may span the whole CSV.
    data=core.load_data('2023-08-31')
    outer=csv(OUT/'validation_metrics.csv');assert len(outer)==270
    bins=csv(OUT/'concentration_bin_metrics.csv');assert len(bins)==1350
    phases=csv(OUT/'phase_metrics.csv');assert len(phases)==1620
    pairings=js(OUT/'outer_pairing_audits.json');assert len(pairings)==27
    assert sum(r['actual_new_rise_fits'] for r in pairings)==63
    physical=[];bin_error=phase_error=0.;real_aliases=0;crossings=[]
    for fold,(cutoff,val_end,_) in FOLDS.items():
        folder=OUT/f'fold_{fold}'
        inventory=csv(ORIGINAL/f'fold_{fold}'/'eligible_training_clusters.csv')
        ids=inventory.endpoint_id.to_numpy(int)
        real=process.frame38(data.iloc[ids],data,ids)
        v0=data.loc[data.date.gt(cutoff)&data.date.le(val_end)]
        val=process.frame38(v0,data,v0.index.to_numpy(int))
        process.input_file(folder/'real_training_inputs.csv',real,data)
        process.input_file(folder/'validation_inputs.csv',val,data)
        assert val.context_date.max()<=val_end
        quota=js(ORIGINAL/f'fold_{fold}'/'quota_capped_inverse.json')
        prep=js(ORIGINAL/f'fold_{fold}'/'fold_preprocessing.json')
        centers=csv(ORIGINAL/f'fold_{fold}'/'cluster_centers.csv')
        real_rises=None;real_predictions=None
        for seed in (42,2026,3407):
            for arm in ('real_only','bootstrap','parent_epoch100'):
                parent=SOURCE/f'fold_{fold}'/f'seed_{seed}'/arm
                actual_parent=SOURCE/f'fold_{fold}'/f'seed_{42 if arm=="real_only" else seed}'/arm
                dest=folder/f'seed_{seed}'/arm
                reference=load(parent/'density_y_delta_q75/predictor.joblib')['model']
                fit_seed=int(reference.rise.random_state)
                pairing=next(p for p in pairings if p['fold']==fold and p['seed']==seed and p['arm']==arm)
                assert pairing['frozen_hashes']==frozen_hashes(reference)
                assert pairing['fit_seed']==fit_seed
                assert Path(pairing['source_training_parent']).resolve()==actual_parent.resolve()
                extra=core.generated(data,fold,seed,arm,cutoff)
                if extra is not None:
                    extra=process.frame38(extra,data,extra.context_id.to_numpy(int))
                    process.input_file(dest/'generated_training.csv',extra,data,generated=arm=='parent_epoch100')
                    assert core.sha(dest/'generated_training.csv')==core.sha(parent/'generated_training.csv')
                    if arm=='parent_epoch100':
                        quality=core.physical_quality(extra,data.loc[data.date.le(cutoff)],quota['total'])
                        core.check_numbers(quality,js(dest/'generator_quality.json'))
                        assert quality['passed']
                        same(core.classify(extra,prep['selection']['selected'],centers,prep['clustering']),
                             extra.assigned_cluster.to_numpy(int))
                        counts=np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas']))
                        same(counts,np.asarray(quota['quotas']))
                        assert (counts<=3*np.asarray(quota['ap_counts'])).all()
                        physical.append(dict(fold=fold,seed=seed,AP_and_quotas_exact=True,**quality))
                reused=arm=='real_only' and seed!=42
                assert pairing['cache_reused']==reused
                assert pairing['actual_new_rise_fits']==(0 if reused else 3)
                if reused:
                    assert not (dest/'fitted_rises').exists()
                    rises=real_rises;real_aliases+=1
                else:
                    rises=check_fits(dest/'fitted_rises',actual_parent/'fitted_rises',real,extra,cutoff,fit_seed,reference)
                    if arm=='real_only':real_rises=rises
                group=outer[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)]
                assert len(group)==10
                predictions={};raw_predictions={}
                for row in group.to_dict('records'):
                    objective=row['objective']
                    mode=choices[fold]['selected_candidate'] if objective=='training_selected' else objective
                    assert row['selected_candidate']==choices[fold]['selected_candidate']
                    assert row['n_real']==len(real) and row['n_generated']==(0 if extra is None else len(extra))
                    p,_=check_prediction(row,val,parent,rises,mode)
                    predictions[objective]=p
                    y=val.PM25.to_numpy(float);delta=y-val.PM25_lag1.to_numpy(float)
                    peak,maximum=int(np.argmax(y)),int(np.argmax(p))
                    assert row['peak_date']==val.context_date.iloc[peak]
                    assert row['maximum_prediction_date']==val.context_date.iloc[maximum]
                    core.check_numbers(dict(peak_observed=y[peak],peak_prediction=p[peak],
                        maximum_prediction=p[maximum],observed_at_maximum_prediction=y[maximum]),row)
                    br=bins[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)]
                    assert len(br)==5
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        m=(y>lo)&(y<=hi);error=p[m]-y[m]
                        rr=br[br.bin_index.eq(index)];assert len(rr)==1
                        bin_error=max(bin_error,core.check_numbers(dict(n=int(m.sum()),
                            rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                            bias=float(error.mean()) if len(error) else None),rr.iloc[0]))
                    ph=phases[phases.fold.eq(fold)&phases.seed.eq(seed)&phases.arm.eq(arm)&phases.objective.eq(objective)]
                    assert len(ph)==6
                    for phase,pm in [('rise',delta>0),('fall',delta<0),('unchanged',delta==0)]:
                        for band,bm in [('all',np.ones(len(y),bool)),('high',y>75)]:
                            m=pm&bm;error=p[m]-y[m]
                            rr=ph[ph.phase.eq(phase)&ph.band.eq(band)];assert len(rr)==1
                            phase_error=max(phase_error,core.check_numbers(dict(n=int(m.sum()),
                                rmse=float(np.sqrt(np.mean(error**2))) if len(error) else None,
                                bias=float(error.mean()) if len(error) else None,
                                mae=float(np.mean(abs(error))) if len(error) else None),rr.iloc[0]))
                    if objective.endswith('_soft'):
                        raw_predictions[objective[:-5]]=csv(row['predictions_path']).raw_rise_magnitude.to_numpy(float)
                same(predictions['training_selected'],predictions[choices[fold]['selected_candidate']])
                assert core.sha(dest/'training_selected/predictor.joblib')==core.sha(dest/choices[fold]['selected_candidate']/'predictor.joblib')
                for dimension in (26,38):
                    a,b=[raw_predictions[f'rise_q{q}_{dimension}'] for q in (75,90)]
                    crossings.append(dict(fold=fold,seed=seed,arm=arm,dimension=dimension,
                        n=len(a),n_q90_below_q75=int((b<a).sum()),minimum_q90_minus_q75=float((b-a).min())))
                if arm=='real_only':
                    if real_predictions is None:real_predictions=predictions
                    else:
                        for mode in predictions:same(predictions[mode],real_predictions[mode])
        print(f'Outer fold {fold}: independent formulas, physical/GAN and source contexts verified.',flush=True)
    assert len(FIT_CHECKS)==75 and real_aliases==6 and len(physical)==9
    assert len(PREDICTION_CHECKS)==315
    assert len(list(OUT.glob('inner/year_*/fitted_rises/*_fit_audit.json')))==12
    assert len(list(OUT.glob('fold_*/seed_*/*/fitted_rises/*_fit_audit.json')))==63
    assert len(list(OUT.glob('fold_*/seed_*/*/*/predictor.joblib')))==270
    events=[json.loads(line) for line in track(OUT/'progress.jsonl').read_text(encoding='utf-8').splitlines()]
    fitted=[r for r in events if r['event']=='rise_fitted']
    assert len(fitted)==75 and [r['cumulative_fits'] for r in fitted]==list(range(1,76))
    selection_index=next(i for i,r in enumerate(events) if r['event']=='selection_frozen')
    assert all(i>selection_index for i,r in enumerate(events) if r.get('stage')=='outer' or r['event']=='outer_arm_complete')
    assert events[-1]['event']=='experiment_complete'
    assert all(core.sha(path)==digest for path,digest in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,
        actual_new_rise_regressor_fits=75,inner_rise_fits=12,outer_rise_fits=63,
        new_GAN_fits=0,new_classifier_fits=0,new_base_fits=0,new_pollution_gate_fits=0,new_nonrise_fits=0,
        all25_training_bundle_original_NPZ_copies_byte_identical=True,
        all75_inputs_targets_masks_weights_SHA_exact=True,
        all75_quantile_baselines_and_first5_pinball_leaves_verified=True,
        pinball_leaf_L2_not_applied=True,all75_full26_or38_bin_thresholds_verified=True,
        inner_prediction_rows=45,outer_prediction_rows=270,
        all315_predictions_reload_and_independent_soft_hard_formulas_exact=True,
        all_frozen_source_density_p38_p26_nonrise_base_gate_specs_unchanged=True,
        real_only_alias_slots=6,real_only_three_display_slots_identical=True,
        all9_physics_AP_and_quota_checks_passed=True,inner_selection_reconstructed_before_outer=True,
        no_old_test_numeric_parse_after_20230831=True,no_new_fits_or_model_mutation_by_audit=True,
        existing_validation_is_exploratory=True,no_incumbent_replacement=True,
        bin_rows_verified=1350,phase_rows_verified=1620,bin_metric_max_abs_error=bin_error,
        phase_metric_max_abs_error=phase_error,source_files_and_snapshots_unchanged=True,
        selected=rebuilt,fit_checks=FIT_CHECKS,prediction_checks=PREDICTION_CHECKS,
        GAN_quality_checks=physical,quantile_crossing_diagnostics=crossings,
        source_sha256=SOURCES,auditor_script_sha256=core.sha(__file__))
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('fit_checks','prediction_checks',
        'GAN_quality_checks','quantile_crossing_diagnostics','source_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    try:
        with threadpool_limits(4):main()
    except Exception:
        traceback.print_exc()
        raise
