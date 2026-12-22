"""Zero-fit audit from saved arrays, original controls and Newton equations."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import audit_phase_increment_20261015 as core

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/phase_weight_fall_20261016'
SOURCE=ROOT/'outputs/density_rise_20261015'
OLD=ROOT/'outputs/process_phase_20261015'
NAMES=list(json.loads((OUT/'protocol_before_fitting.json').read_text(encoding='utf-8'))['raw_input_names'])
CASES={'phase_natural_score':('q75_process_phase','natural_phase_38'),
       'density_natural_score':('density_y_delta_q75','natural_phase_38'),
       'phase_nonrise_mse_38':('q75_process_phase','nonrise_mse_38'),
       'density_nonrise_mse_38':('density_y_delta_q75','nonrise_mse_38')}
CONTROLS=['original_hgb','q75_process_phase','density_y_delta_q75']
FOLDS={'main':('2022-02-28',[2020,2021]),'historical_2020':('2020-02-29',[2018,2019]),
       'historical_2021':('2021-02-28',[2019,2020])}
SOURCES={};CHECKS=[]


def track(path):
    p=Path(path).resolve();h=core.sha(p)
    assert str(p) not in SOURCES or SOURCES[str(p)]==h
    SOURCES[str(p)]=h
    return p
def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8'))
def load(path):return joblib.load(track(path))
def same(a,b,tol=0.):return core.same(a,b,tol)


def check_fit(folder,real,extra):
    frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    delta=y-frame.PM25_lag1.to_numpy(float);mask=delta<=0;label=(delta>0).astype(int)
    raw=np.where(real.PM25.to_numpy(float)>75,8.,1.);w=np.r_[raw/raw.mean(),np.full(len(frame)-len(real),.25)]
    nw=np.r_[np.ones(len(real)),np.full(len(frame)-len(real),.25)]
    with np.load(track(folder/'fit_arrays.npz'),allow_pickle=False) as saved:
        for name,value in dict(x38=x,y=y,delta=delta,nonrise_mask=mask,phase_label=label,weights=w,
                               natural_phase_weights=nw,context_id=frame.context_id.to_numpy(int)).items():
            np.testing.assert_array_equal(saved[name],value)
    audit=js(folder/'training_audit.json');assert frame.context_date.le(audit['train_end']).all()
    for name,value in [('x38',x),('y',y),('delta',delta),('weights',w),('nonrise_mask',mask)]:
        assert audit[name+'_sha256']==core.array_sha(value)
    assert audit['source_match']['full_x38_sha256']==core.array_sha(x)
    assert audit['source_match']['sample_weight_sha256']==core.array_sha(w)
    models={}
    for kind in ('natural_phase_38','nonrise_mse_38'):
        is_phase=kind=='natural_phase_38';m=np.ones(len(x),bool) if is_phase else mask
        xx=x[m];target=label[m] if is_phase else -delta[m];weight=nw[m] if is_phase else w[m]
        a=js(folder/f'{kind}_fit_audit.json');model=load(folder/f'{kind}.joblib')
        for name,value in [('x',xx),('target',target),('weights',weight),('fit_mask',m)]:
            assert a[name+'_sha256']==core.array_sha(value)
        assert all(model.get_params()[k]==v for k,v in a['parameters'].items())
        assert model.n_features_in_==38 and model.n_iter_==200 and not model.do_early_stopping_
        expected=float(np.average(target,weights=weight))
        if is_phase:
            expected=float(np.log(expected/(1-expected)));same(model.classes_,[0,1])
        baseline=same(model._baseline_prediction.ravel()[0],expected,1e-14)
        for column,stored in zip(xx.T,model._bin_mapper.bin_thresholds_):
            column=np.sort(column);distinct=np.unique(column).astype(float)
            bins=(distinct[:-1]+distinct[1:])*.5 if len(distinct)<=model.max_bins else np.percentile(column,np.linspace(0,100,model.max_bins+1)[1:-1],method='midpoint')
            same(stored,bins)
        leaf_error,leaves=core.check_first_five_newton_steps(model,xx,target,weight,'classifier' if is_phase else 'regressor')
        CHECKS.append(dict(folder=str(folder),learner=kind,arrays_and_weights_sha_exact=True,
            baseline_error=baseline,first5_Newton_leaf_max_error=leaf_error,first5_verified_leaves=leaves))
        models[kind]=model
    return models


def check_prediction(row,frame,source_parent,components,mode):
    saved=csv(row['predictions_path']);model=load(row['model_path'])['model']
    x=frame[NAMES].to_numpy(float);y=frame.PM25.to_numpy(float)
    assert saved.date.tolist()==frame.context_date.tolist();same(saved.observed_pm25,y)
    p=saved.predicted_pm25.to_numpy(float);same(model.predict(x),p)
    if mode in CASES:
        anchor,kind=CASES[mode];reference=load(source_parent/anchor/'predictor.joblib')['model']
        a=csv(source_parent/anchor/'predictions.csv')
        assert joblib.hash(model.reference)==joblib.hash(reference)
        assert joblib.hash(model.component)==joblib.hash(components[kind])
        assert model.component_kind==kind
        prob=components[kind].predict_proba(x)[:,1] if kind=='natural_phase_38' else a.rise_probability.to_numpy(float)
        raw_down=components[kind].predict(x) if kind=='nonrise_mse_38' else a.raw_nonrise_magnitude.to_numpy(float)
        lag=frame.PM25_lag1.to_numpy(float);down=np.clip(raw_down,0,lag);up=a.rise_magnitude.to_numpy(float)
        tail=np.maximum(0,lag+prob*up-(1-prob)*down)
        expected=a.base_prediction.to_numpy(float)+a.mixing_fraction.to_numpy(float)*(tail-a.base_prediction.to_numpy(float))
        for name,value in [('predicted_pm25',expected),('rise_probability',prob),('raw_nonrise_magnitude',raw_down),
                           ('nonrise_magnitude',down),('tail_prediction',tail)]:same(saved[name],value)
        for name in ('base_prediction','gate_probability','mixing_fraction','raw_rise_magnitude','rise_magnitude','original_prediction'):
            same(saved[name],a[name])
    else:
        ref=load(source_parent/mode/'predictor.joblib')['model'];assert joblib.hash(model)==joblib.hash(ref)
        same(p,csv(source_parent/mode/'predictions.csv').predicted_pm25)
    expected=core.metrics(y,p)
    for key,value in expected.items():
        if value is not None and key in row:same(value,row[key],1e-12)
    return p


def selected(inner,specs):
    result={}
    for fold,(_,years) in FOLDS.items():
        candidates=[]
        for mode in ['q75_process_phase','density_y_delta_q75',*CASES]:
            stats=[]
            for year in years:
                pair=inner[inner.year.eq(year)&inner.spec_id.eq(specs[fold]['id'])].set_index('candidate')
                a,b=pair.loc['original_hgb'],pair.loc[mode];ob,nb=abs(a.bias_high),abs(b.bias_high)
                stats.append((b.rmse_high/a.rmse_high,b.rmse_all/a.rmse_all,b.rmse_clean/a.rmse_clean,nb/ob if ob>=1 else None,nb<=ob if ob<1 else True))
            mh=float(np.mean([s[0] for s in stats]));ma=float(np.mean([s[1] for s in stats]));bs=[s[3] for s in stats if s[3] is not None];mb=float(np.mean(bs)) if bs else 1.
            eligible=max(s[0] for s in stats)<=1.05 and mh<=.98 and max(s[1] for s in stats)<=1.05 and max(s[2] for s in stats)<=1.10 and (mb<=.95 if bs else True) and all(s[4] for s in stats)
            if eligible:candidates.append((.6*mh+.3*mb+.1*ma,mode))
        result[fold]=min(candidates)[1] if candidates else 'original_hgb'
    return result


def main():
    assert js(OUT/'experiment_complete.json')['completed']
    assert not (OUT/'integrity_audit.json').exists(), 'Refusing overwrite'
    track(__file__);protocol=js(OUT/'protocol_before_fitting.json')
    for path,digest in js(OUT/'source_integrity_after.json')['source_sha256'].items():assert core.sha(path)==digest
    fits=csv(OUT/'fit_counts.csv');assert len(fits)==50 and (fits.kind=='classifier').sum()==25
    choices=js(OUT/'inner_selection_frozen.json')['decisions'];specs={f:r['spec'] for f,r in choices.items()}
    inner=csv(OUT/'inner_metrics.csv');assert len(inner)==35
    with threadpool_limits(4):
        for year in sorted(inner.year.unique()):
            folder=OUT/'inner'/f'year_{year}';real=csv(folder/'real_training_inputs.csv');val=csv(folder/'validation_inputs.csv')
            components=check_fit(folder/'fitted_components',real,None)
            for row in inner[inner.year.eq(year)].to_dict('records'):
                check_prediction(row,val,SOURCE/'inner'/f'year_{year}'/row['spec_id'],components,row['candidate'])
        rebuilt=selected(inner,specs);assert rebuilt=={f:r['selected_candidate'] for f,r in choices.items()}
        # Outer metrics are deliberately not read until selection was reconstructed.
        outer=csv(OUT/'validation_metrics.csv');bins=csv(OUT/'concentration_bin_metrics.csv');phases=csv(OUT/'phase_metrics.csv')
        assert len(outer)==216 and len(bins)==1080 and len(phases)==1296
        pairings=js(OUT/'outer_pairing_audits.json');assert sum(r['actual_new_component_fits'] for r in pairings)==42
        physical=[]
        for fold in FOLDS:
            real=csv(OUT/f'fold_{fold}/real_training_inputs.csv');val=csv(OUT/f'fold_{fold}/validation_inputs.csv')
            real_only_components=None
            for seed in (42,2026,3407):
                for arm in ('real_only','bootstrap','parent_epoch100'):
                    parent=OUT/f'fold_{fold}'/f'seed_{seed}'/arm
                    if arm=='real_only' and seed!=42:components=real_only_components
                    else:
                        extra=None if arm=='real_only' else csv(parent/'generated_training.csv')
                        if arm=='parent_epoch100':
                            full=['PM25','MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10','U100','V100','U500','V500','U850','V850','TP','WS','DI','RI_proxy']
                            extra[full]=extra[full].astype(np.float32)
                            quota=js(ROOT/'outputs/class_consistency_20261013'/f'fold_{fold}'/'quota_capped_inverse.json')
                            quality=core.physical_quality(extra,real,quota['total']);assert quality['passed']
                            assert np.array_equal(np.bincount(extra.requested_cluster.to_numpy(int),minlength=len(quota['quotas'])),quota['quotas'])
                            physical.append(dict(fold=fold,seed=seed,passed=True))
                        components=check_fit(parent/'fitted_components',real,extra)
                        if arm=='real_only':real_only_components=components
                    group=outer[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)]
                    cache={}
                    for row in group.to_dict('records'):
                        mode=choices[fold]['selected_candidate'] if row['objective']=='training_selected' else row['objective']
                        p=check_prediction(row,val,SOURCE/f'fold_{fold}'/f'seed_{seed}'/arm,components,mode)
                        cache[row['objective']]=p;y=val.PM25.to_numpy(float);delta=y-val.PM25_lag1.to_numpy(float)
                        for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                            m=(y>lo)&(y<=hi);e=p[m]-y[m];saved=bins[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(row['objective'])&bins.bin_index.eq(index)].iloc[0]
                            assert saved.n==m.sum()
                            if len(e):same(saved.rmse,np.sqrt(np.mean(e**2)));same(saved.bias,e.mean())
                        for phase,pm in [('rise',delta>0),('fall',delta<0),('unchanged',delta==0)]:
                            for band,bm in [('all',np.ones(len(y),bool)),('high',y>75)]:
                                m=pm&bm;e=p[m]-y[m];saved=phases[phases.fold.eq(fold)&phases.seed.eq(seed)&phases.arm.eq(arm)&phases.objective.eq(row['objective'])&phases.phase.eq(phase)&phases.band.eq(band)].iloc[0]
                                assert saved.n==m.sum()
                                if len(e):same(saved.rmse,np.sqrt(np.mean(e**2)));same(saved.bias,e.mean());same(saved.mae,np.mean(abs(e)))
                    same(cache['training_selected'],cache[choices[fold]['selected_candidate']])
    assert len(CHECKS)==50
    assert all(core.sha(p)==h for p,h in SOURCES.items())
    result=dict(verified=True,status='passed',new_fits_by_audit=0,actual_new_phase_classifiers=25,actual_new_nonrise_regressors=25,
        all50_training_arrays_targets_masks_weights_SHA_exact=True,all50_baselines_bins_and_first5_Newton_leaves_checked=True,
        all216_predictions_reload_and_separate_formula_exact=True,all_frozen_references_exact=True,
        inner_selection_rebuilt_before_outer=True,inner_selected=rebuilt,physical_GAN_sets=physical,
        bins_verified=1080,phase_rows_verified=1296,source_unchanged=True,no_old_test_numeric_loading=True,
        model_checks=CHECKS,source_sha256=SOURCES)
    (OUT/'integrity_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('model_checks','source_sha256')},ensure_ascii=False))


if __name__=='__main__':main()
