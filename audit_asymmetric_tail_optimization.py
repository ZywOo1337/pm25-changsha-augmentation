"""Independent saved-state audit of the fixed 3:1 tail loss; never fits."""
from pathlib import Path
import hashlib
import inspect
import json

import audit_quantile_tail_optimization as a
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from asymmetric_tail_models import AsymmetricHalfSquaredError
from sklearn.ensemble._hist_gradient_boosting.gradient_boosting import BaseHistGradientBoosting

ROOT=a.ROOT
OUT=ROOT/'outputs/asymmetric_tail_optimization_20261014'
QOUT=a.OUT
OBJECTIVE='asymmetric_squared_3to1'
OBJECTIVES=['squared_error',OBJECTIVE,'training_selected']


def pair(reference,new):
    assert reference.spec==new.spec and reference.feature_names==new.feature_names==a.NAMES
    assert a.semantic_hash(reference.base)==a.semantic_hash(new.base)
    assert a.semantic_hash(reference.gate)==a.semantic_hash(new.gate)
    old,params=reference.tail.get_params(deep=False),new.tail.get_params(deep=False)
    assert old['loss']=='squared_error' and old['quantile'] is None
    assert type(new.tail.loss) is AsymmetricHalfSquaredError and new.tail.loss.under_penalty==3.
    assert new.tail._loss is new.tail.loss and not new.tail._loss.constant_hessian
    assert new.tail._loss.differentiable and not new.tail._loss.approx_hessian
    for key in old:
        if key!='loss':assert a.semantic_hash(old[key])==a.semantic_hash(params[key]),key
    assert type(reference.tail) is type(new.tail)
    return params


def intercept(y,w):
    lo,hi=float(min(y)),float(max(y))
    for _ in range(100):
        mid=lo+(hi-lo)/2
        gradient=np.sum(w*np.where(mid<y,3.,1.)*(mid-y))
        if gradient<0:lo=mid
        else:hi=mid
    return lo+(hi-lo)/2


def helper_check(record,x,y,w,reference,new):
    assert record['training_array_sha256']=={n:a.helper_array_sha(v) for n,v in [('x',x),('y',y),('sample_weight',w)]}
    assert record['changed_params']==['loss'] and record['quantile_still_none']
    assert record['reference_composite_hash_before']==record['reference_composite_hash_after']
    assert record['base_shared_hash']==joblib.hash(reference.base,hash_name='sha1')
    assert record['gate_shared_hash']==joblib.hash(reference.gate,hash_name='sha1')
    assert record['reference_tail_params']==reference.tail.get_params(deep=False)
    params=new.tail.get_params(deep=False).copy();params['loss']=new.tail.loss.metadata()
    assert record['asymmetric_tail_params']==params and record['loss_metadata']==new.tail.loss.metadata()
    assert record['actual_new_tail_fits']==1 and record['new_base_fits']==record['new_gate_fits']==0
    assert record['weights_passed_unchanged'] and record['no_training_weight_renormalization']
    assert record['sample_weight_total']==float(w.sum())
    assert record['sample_weight_minimum']==float(w.min()) and record['sample_weight_maximum']==float(w.max())
    baseline=float(new.tail._baseline_prediction.ravel()[0]);expected=intercept(y,w)
    error=abs(baseline-expected)
    assert error<=1e-10,(baseline,expected,error)
    return error


def math_and_path():
    # Formula and buffer test without estimator fitting or experimental targets.
    loss=AsymmetricHalfSquaredError(3.)
    y=np.array([0.,2.,6.,1.,-3.]);p=np.array([-1.,3.,2.,1.,-2.]);w=np.array([2.,.5,0.,3.,4.])
    e=p-y;factor=w*np.where(e<0,3.,1.)
    expected=[.5*factor*e*e,factor*e,factor]
    actual=[loss.loss(y,p,w),loss.gradient(y,p,w),loss.hessian(y,p,w)]
    for left,right in zip(expected,actual):np.testing.assert_array_equal(left,right)
    g=np.empty((5,1),dtype=np.float32);h=np.empty((5,1),dtype=np.float32)
    got=loss.gradient_hessian(y,p,w,gradient_out=g,hessian_out=h)
    np.testing.assert_array_equal(g[:,0],expected[1].astype(np.float32))
    np.testing.assert_array_equal(h[:,0],expected[2].astype(np.float32))
    assert np.shares_memory(got[0],g) and np.shares_memory(got[1],h)
    step=1e-5;away=e!=0
    fdg=(loss.loss(y,p+step,w)-loss.loss(y,p-step,w))/(2*step)
    fdh=(loss.gradient(y,p+step,w)-loss.gradient(y,p-step,w))/(2*step)
    gradient_error=float(np.max(abs(fdg[away]-expected[1][away])))
    hessian_error=float(np.max(abs(fdh[away]-expected[2][away])))
    assert gradient_error<1e-7 and hessian_error<1e-7
    assert abs(loss.fit_intercept_only(y,w)-intercept(y,w))<1e-12
    source=inspect.getsource(BaseHistGradientBoosting.fit)
    for statement in ['self._loss = self.loss','self._loss.fit_intercept_only(',
                      'self._loss.gradient_hessian(','if self._loss.constant_hessian:']:
        assert statement in source,statement
    assert source.index('self._loss = self.loss')<source.index('self._loss.fit_intercept_only(')<source.index('self._loss.gradient_hessian(')
    return dict(formula_exact=True,weights_applied_once=True,output_F32_buffers_exact=True,
                finite_difference_gradient_max_error=gradient_error,finite_difference_hessian_max_error=hessian_error,
                initial_intercept_independent_root_exact=True,installed_HGB_fit_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                installed_HGB_calls_custom_BaseLoss_object=True,expectile_level=.75,not_quantile_coverage=True,no_fit_called=True)


def run():
    assert (OUT/'experiment_complete.json').exists()
    done=a.read(OUT/'experiment_complete.json');protocol=a.read(OUT/'protocol_before_fitting.json')['protocol']
    frozen=a.read(OUT/'inner_selection_frozen.json');inner_done=a.read(OUT/'inner_complete.json')
    assert done['completed'] and protocol['fixed_underprediction_penalty']==3. and protocol['overprediction_penalty']==1.
    assert protocol['altered_HGB_param_names']==['loss'] and protocol['no_penalty_search'] and protocol['outer_never_selects']
    assert protocol['q75_inner_comparisons_sha256']==a.sha(QOUT/'inner_comparisons.csv')
    assert frozen['protocol_sha256']==a.sha(OUT/'protocol_before_fitting.json')
    assert frozen['metrics_sha256']==a.sha(OUT/'inner_metrics.csv')
    specs=protocol['fixed_original_spec']
    original=a.read(a.HIGH/'inner_selection_frozen.json')['decisions']
    assert specs=={f:v['environment_history_26']['guarded']['spec'] for f,v in original.items()}
    for stage in ['inner','outer']:
        for name,value in a.read(OUT/f'runtime_code_sha256_{stage}.json').items():
            assert a.sha(ROOT/name)==a.sha(OUT/'code_snapshot'/name)==value
    math=math_and_path();maximum_prediction=maximum_metric=maximum_bins=maximum_intercept=0.
    inner=a.csv(OUT/'inner_metrics.csv');qinner=a.csv(QOUT/'inner_metrics.csv');comparisons=a.csv(OUT/'inner_comparisons.csv')
    data=a.load_data('2022-02-28');inner_map={};inner_hashes=set();model_checks=[];source_controls={}
    for annual in sorted((QOUT/'inner').glob('year_*')):
        year=int(annual.name.split('_')[1]);start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        train=data.iloc[7:].loc[data.iloc[7:].date.lt(start)];validation=data.loc[data.date.between(start,end)]
        assert train.date.max()<validation.date.min()
        x=train[a.NAMES].to_numpy(float);y=train.PM25.to_numpy(float);w=a.weights(y,0,'flat_8')
        source_folders=sorted(annual.glob('*/squared_error'));reference=joblib.load(source_folders[0]/'predictor.joblib')['model']
        for source in source_folders:
            sid=source.parent.name;folder=OUT/'inner'/f'year_{year}'/sid;models={}
            source_controls[str(source/'predictor.joblib')]=a.sha(source/'predictor.joblib')
            source_model=joblib.load(source/'predictor.joblib')['model']
            for objective in ['squared_error',OBJECTIVE]:
                model,metric,error,p=a.predict_check(folder/objective,validation);models[objective]=model
                maximum_prediction=max(maximum_prediction,error)
                row=inner.loc[inner.year.eq(year)&inner.spec_id.eq(sid)&inner.objective.eq(objective)]
                assert len(row)==1 and row.iloc[0].n_train==len(train)
                maximum_metric=max(maximum_metric,a.compare_metrics(metric,row.iloc[0]))
                inner_map[(year,sid,objective)]=metric
                if objective=='squared_error':
                    assert a.semantic_hash(model)==a.semantic_hash(source_model)
                    old=qinner.loc[qinner.year.eq(year)&qinner.spec_id.eq(sid)&qinner.objective.eq('squared_error')]
                    assert len(old)==1;maximum_metric=max(maximum_metric,a.compare_metrics(metric,old.iloc[0]))
                    np.testing.assert_array_equal(p,a.csv(source/'predictions.csv').predicted_pm25.to_numpy())
                model_checks.append(dict(stage='inner',year=year,spec_id=sid,objective=objective,max_prediction_error=error))
            pair(models['squared_error'],models[OBJECTIVE]);inner_hashes.add((year,a.semantic_hash(models[OBJECTIVE].tail)))
            record=a.read(folder/'pairing_audit.json')
            assert record['training_X_sha256']==a.array_sha(x) and record['training_y_sha256']==a.array_sha(y) and record['tail_weights_sha256']==a.array_sha(w)
            assert Path(record['source_reference'])==source and record['source_reference_sha256']==a.sha(source/'predictor.joblib')
            assert Path(record['tail_fitting_reference'])==source_folders[0]
            assert record['actual_route_base_hash']==record['new_base_hash'] and record['actual_route_gate_hash']==record['new_gate_hash']
            maximum_intercept=max(maximum_intercept,helper_check(record['shared_fitted_tail_audit'],x,y,w,reference,models[OBJECTIVE]))
    assert len(inner)==10 and len(inner_hashes)==inner_done['new_regressor_fits']==4 and inner_done['new_real_only_gate_fits']==0
    guards=protocol['guards_each_annual'];decisions=[];guard_rows=[]
    for fold,(_,_,years) in protocol['folds'].items():
        sid=specs[fold]['id'];passes=[]
        for year in years:
            old,new=[inner_map[(year,sid,o)] for o in ['squared_error',OBJECTIVE]]
            near=abs(old['bias_pollution'])<1.
            bias=abs(new['bias_pollution'])<=abs(old['bias_pollution']) if near else abs(new['bias_pollution'])/abs(old['bias_pollution'])<=guards['high_abs_bias_ratio_max']
            ratios=dict(high_rmse_ratio=new['rmse_pollution']/old['rmse_pollution'],high_abs_bias_ratio=abs(new['bias_pollution'])/max(abs(old['bias_pollution']),1e-8),
                        overall_rmse_ratio=new['rmse_all']/old['rmse_all'],clean_rmse_ratio=new['rmse_clean']/old['rmse_clean'],
                        sign_imbalance_change=new['sign_imbalance_pollution']-old['sign_imbalance_pollution'])
            accepted=bool(ratios['high_rmse_ratio']<=guards['high_rmse_ratio_max'] and bias and ratios['overall_rmse_ratio']<=guards['overall_ratio_max']
                          and ratios['clean_rmse_ratio']<=guards['clean_ratio_max'] and ratios['sign_imbalance_change']<=1e-12)
            saved=comparisons.loc[comparisons.fold.eq(fold)&comparisons.year.eq(year)]
            assert len(saved)==1 and bool(saved.iloc[0].guard_passed)==accepted
            assert bool(saved.iloc[0].near_zero_original_bias)==near and bool(saved.iloc[0].absolute_bias_guard_passed)==bias
            maximum_metric=max(maximum_metric,a.compare_metrics(ratios,saved.iloc[0]));passes.append(accepted)
            guard_rows.append(dict(fold=fold,year=year,accepted=accepted,**ratios))
        selected=OBJECTIVE if all(passes) else 'squared_error'
        assert frozen['decisions'][fold]['selected_objective']==selected and frozen['decisions'][fold]['spec']==specs[fold]
        decisions.append(dict(fold=fold,selected=selected,each_year_pass=passes,exact=True))
    # Outer records are opened after all chronological training-only choices.
    data=a.load_data('2023-08-31');outer=a.csv(OUT/'validation_metrics.csv');bins=a.csv(OUT/'concentration_bin_metrics.csv')
    fits=a.csv(OUT/'fit_counts.csv');pairings=a.read(OUT/'outer_pairing_audits.json');fitkeys=set();aliases=0;real_uniques={}
    assert len(outer)==done['prediction_rows']==108 and len(bins)==done['bin_rows']==540
    for fold,(end,val_end,_) in protocol['folds'].items():
        ids=a.csv(a.OLD/f'fold_{fold}'/'eligible_training_clusters.csv').endpoint_id.to_numpy(int)
        real=data.iloc[ids];validation=data.loc[data.date.gt(end)&data.date.le(val_end)];assert real.date.max()<=pd.Timestamp(end)
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                source=a.HIGH/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26/real_only/guarded' if arm=='real_only' else a.ALIGN/f'fold_{fold}'/f'seed_{seed}'/'predictors'/arm/'weight_0.25/history26_guarded'
                path=source/'predictor.joblib';source_controls[str(path)]=a.sha(path);reference=joblib.load(path)['model']
                frame=a.generated(data,fold,seed,arm,end);ng=0 if frame is None else len(frame)
                x=real[a.NAMES].to_numpy(float);y=real.PM25.to_numpy(float)
                if frame is not None:x=np.r_[x,frame[a.NAMES].to_numpy(float)];y=np.r_[y,frame.PM25.to_numpy(float)]
                w=a.weights(real.PM25.to_numpy(float),ng,'flat_8')
                record=next(v for v in pairings if v['fold']==fold and v['seed']==seed and v['arm']==arm)
                assert record['source_model_sha256']==a.sha(path) and record['X_sha256']==a.array_sha(x) and record['y_sha256']==a.array_sha(y) and record['weights_sha256']==a.array_sha(w)
                assert record['n_real']==len(real) and record['n_generated']==ng and record['synthetic_per_row_weight']==.25
                assert np.isclose(record['real_weight_total'],len(real)) and record['synthetic_weight_total']==ng*.25
                key=(fold,arm,joblib.hash(reference));actual=key not in fitkeys;fitkeys.add(key)
                fitrow=fits.loc[fits.fold.eq(fold)&fits.seed.eq(seed)&fits.arm.eq(arm)]
                assert len(fitrow)==1 and fitrow.iloc[0].new_regressor_fits==int(actual) and fitrow.iloc[0].new_gate_fits==0
                models={};preds={}
                for objective in OBJECTIVES:
                    folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm/objective
                    model,metric,error,p=a.predict_check(folder,validation);models[objective]=model;preds[objective]=p
                    maximum_prediction=max(maximum_prediction,error)
                    row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(row)==1 and row.iloc[0].selected_objective==frozen['decisions'][fold]['selected_objective']
                    maximum_metric=max(maximum_metric,a.compare_metrics(metric,row.iloc[0]))
                    if objective=='squared_error':
                        assert a.semantic_hash(model)==a.semantic_hash(reference)
                        np.testing.assert_array_equal(p,a.csv(source/'predictions.csv').predicted_pm25.to_numpy())
                    model_checks.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,objective=objective,max_prediction_error=error))
                    for i,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        yy=validation.PM25.to_numpy();mask=(yy>lo)&(yy<=hi);e=p[mask]-yy[mask]
                        b=bins.loc[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)&bins.bin_index.eq(i)]
                        assert len(b)==1
                        expected=dict(n=len(e),rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,bias=float(e.mean()) if len(e) else None,below_fraction=float(np.mean(e<0)) if len(e) else None)
                        maximum_bins=max(maximum_bins,a.compare_metrics(expected,b.iloc[0]))
                pair(models['squared_error'],models[OBJECTIVE])
                assert record['base_model_hash']==joblib.hash(reference.base) and record['gate_model_hash']==joblib.hash(reference.gate)
                assert record['source_tail_hash']==joblib.hash(reference.tail)
                maximum_intercept=max(maximum_intercept,helper_check(record['helper_audit'],x,y,w,reference,models[OBJECTIVE]))
                selected=frozen['decisions'][fold]['selected_objective'];np.testing.assert_array_equal(preds['training_selected'],preds[selected])
                assert a.semantic_hash(models['training_selected'])==a.semantic_hash(models[selected]);aliases+=1
                if arm=='real_only':real_uniques.setdefault(fold,set()).add(a.semantic_hash(models[OBJECTIVE]))
    assert len(fitkeys)==done['new_outer_regressor_fits']==30 and all(len(v)==1 for v in real_uniques.values())
    assert all(a.sha(path)==value for path,value in source_controls.items())
    first=a.read(a.ALIGN/'diagnostics/immutable_first_phase_source_manifest.json')['sha256']
    assert all(a.sha(path)==value for path,value in first.items())
    science=a.read(a.FIRST/'runtime_code_sha256_train.json');assert all(a.sha(ROOT/name)==value for name,value in science.items())
    mathaudit=a.read(OUT/'diagnostics/asymmetric_loss_math_interface_audit.json')
    assert mathaudit.get('verified',mathaudit.get('passed',False))
    assert all(a.sha(path)==value for path,value in a.SOURCES.items())
    report=dict(verified=True,no_new_fit=True,no_GAN_fit=True,no_old_test_target_parse=True,no_old_test_scoring=True,
                audit_code_sha256=a.sha(__file__),shared_independent_utility_sha256=a.sha(a.__file__),sources_sha256=a.SOURCES,
                inner_model_reload_count=10,inner_MSE_source_reload_count=5,outer_model_reload_count=108,outer_source_model_reload_count=36,
                model_predictions_and_components_max_abs_error=maximum_prediction,metrics_max_abs_error=maximum_metric,
                concentration_bins_verified=540,concentration_bins_max_abs_error=maximum_bins,initial_expectile_baseline_max_abs_error=maximum_intercept,
                independent_math_and_installed_HGB_path_audit=math,original_math_interface_audit_sha256=a.sha(OUT/'diagnostics/asymmetric_loss_math_interface_audit.json'),
                actual_new_inner_regressor_fits=4,new_inner_gate_fits=0,actual_new_outer_regressor_fits=30,new_outer_gate_fits=0,
                inner_selection_reconstructed=decisions,all_four_data_arms_share_one_frozen_decision_per_fold=True,
                training_selected_model_and_predictions_exact_alias_count=aliases,only_HGB_loss_changed=True,fixed_penalty_3_to_1=True,
                base_gate_spec_features_and_training_arrays_preserved=True,saved_q75_round_MSE_inner_controls_exactly_reproduced=True,
                old_outer_MSE_predictions_exactly_reproduced=True,real_tail_weights='flat8 real PM>75 with mean1 within real group',synthetic_per_row_weight=.25,
                real_only_displayed_three_seeds_but_unique_model_per_fold=1,first_phase_immutable_files_verified=len(first),old_scientific_code_verified=science,
                HGB_state_equality='recursive value fingerprint including each named structured node field; padding and stride not model state',
                no_outer_or_B_used_for_selection=True,q75_models_never_controls=True,source_controls_unchanged=True,
                limitations=['3:1 asymmetric square targets weighted 0.75 expectile, not a 75% quantile or 50/50 residual signs.',
                             'Repeated annual inner and existing outer validations remain exploratory.',
                             'Independent audit performs no fit; implementation smoke training is separate from formal experiment fits.'])
    destination=OUT/'diagnostics';pd.DataFrame(model_checks).to_csv(destination/'independent_model_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(guard_rows).to_csv(destination/'independent_inner_guards.csv',index=False,encoding='utf-8-sig')
    (OUT/'integrity_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['verified','model_predictions_and_components_max_abs_error','metrics_max_abs_error','concentration_bins_max_abs_error',
          'initial_expectile_baseline_max_abs_error','inner_selection_reconstructed','actual_new_outer_regressor_fits']},ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(4):run()
