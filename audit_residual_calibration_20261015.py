"""Independent saved-state/time/KKT audit. Does not call any fit function."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import audit_quantile_tail_optimization as a

ROOT=a.ROOT;OUT=ROOT/'outputs/residual_calibration_20261015'
NAMES=a.NAMES+['NO2lag1','DIlag1']
METHODS={'scalar_expanding':'scalar','process_ridge':'unconstrained','process_ridge_physical':'signconstrained'}
OBJECTIVES=['uncalibrated']+list(METHODS)+['training_selected']
D_NAMES=['gap','pm_change','no2_change','log_di_change']


def load(path):
    a.SOURCES[str(path)]=a.sha(path)
    return joblib.load(path)


def data(end):
    frame=a.load_data(end)
    frame['NO2lag1']=frame.NO2.shift(1);frame['DIlag1']=frame.DI.shift(1)
    return frame


def process(frame,p):
    return np.column_stack([frame.PM25_lag1.to_numpy()-p,(frame.PM25_lag1-frame.PM25_lag2).to_numpy(),
        (frame.NO2-frame.NO2lag1).to_numpy(),np.log1p(frame.DI.to_numpy())-np.log1p(frame.DIlag1.to_numpy())])


def array_hash(values):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(values,dtype='<f8').tobytes()).hexdigest()


def same(values,expected,tol=1e-10):
    difference=float(np.max(np.abs(np.asarray(values)-np.asarray(expected)))) if np.size(expected) else 0.
    assert difference<=tol,difference
    return difference


def pool(route,last_year):
    result=pd.concat([a.csv(OUT/'oof'/f'year_{year}'/route/'predictions.csv') for year in range(2017,last_year+1)],ignore_index=True)
    assert result.date.is_unique and pd.to_datetime(result.date).is_monotonic_increasing
    assert result.date.min()=='2017-03-01'
    assert pd.to_datetime(result.date).max()==pd.Timestamp(f'{last_year+1}-03-01')-pd.Timedelta(days=1)
    return result


def check_calibrator(cal,audit,frame):
    p=frame.predicted.to_numpy();g=frame.risk.to_numpy();y=frame.observed.to_numpy();D=frame[D_NAMES].to_numpy()
    assert np.isfinite(D).all() and np.isfinite(p).all() and ((g>=0)&(g<=1)).all()
    n=len(y);high=y>75.;w=np.where(high,8.,1.);w/=w.mean();r=y-p
    mean=np.average(D,axis=0,weights=w);std=np.sqrt(np.average((D-mean)**2,axis=0,weights=w));std=np.where(std<1e-12,1.,std)
    cap=float(np.quantile(abs(r[high]),.95)) if high.sum()>=20 else 0.
    maximum=max(same(cal.process_mean,mean),same(cal.process_std,std),same(cal.cap,cap))
    assert cal.fit_rows==n and cal.high_rows==int(high.sum())
    assert cal.enabled==bool(high.sum()>=20 and cap>0 and np.any(g>0))
    assert cal.ridge_lambda==(0 if cal.method=='scalar' else .01*n)
    assert audit['input_sha256']=={name:array_hash(value) for name,value in [('p',p),('g',g),('D',D),('y',y),('weights',w)]}
    assert audit['normalized_weight_sum']==float(w.sum()) and audit['normalized_weight_mean']==float(w.mean())
    assert audit['intercept_penalized'] is False and audit['std_is_weighted_population']
    assert audit['target_provenance_verified_by_helper'] is False and audit['caller_must_supply_real_chronological_OOF_only']
    for key,value in cal.metadata().items():
        assert audit[key]==value,(key,audit[key],value)
    design=g[:,None]*np.column_stack([np.ones(n),(D-mean)/std]);coef=cal.coefficients
    raw=design@coef if cal.enabled else np.zeros(n);clipped=np.clip(raw,-cap,cap)
    maximum=max(maximum,same(cal.raw_correction(g,D),raw),same(cal.correction(g,D),clipped))
    maximum=max(maximum,same(audit['original_weighted_SSE'],np.sum(w*r*r),1e-7),
        same(audit['raw_weighted_SSE'],np.sum(w*(r-raw)**2),1e-7),same(audit['clipped_weighted_SSE'],np.sum(w*(r-clipped)**2),1e-7))
    gradient=design.T@(w*(raw-r))+cal.ridge_lambda*np.r_[0.,coef[1:]]
    scale=max(1.,float(np.max(abs(design.T@(w*r)))))
    kkt=0.
    if not cal.enabled:np.testing.assert_array_equal(coef,np.zeros(5))
    elif cal.method=='scalar':
        expected=max(0.,float(np.sum(w*g*r)/np.sum(w*g*g)));same(coef,[expected,0,0,0,0])
        kkt=abs(gradient[0]) if expected>1e-8 else max(0.,-gradient[0])
    elif cal.method=='unconstrained':kkt=float(np.max(abs(gradient)))
    elif cal.method=='signconstrained':
        assert (coef[1:4]>=-1e-10).all() and coef[4]<=1e-10
        errors=[abs(gradient[0])]
        for j in range(1,4):errors.append(abs(gradient[j]) if coef[j]>1e-7 else max(0.,-gradient[j]))
        errors.append(abs(gradient[4]) if coef[4]<-1e-7 else max(0.,gradient[4]))
        kkt=float(max(errors));assert audit['solver']['success']
    else:raise AssertionError(cal.method)
    assert kkt/scale<=1e-7,(cal.method,kkt,scale,coef,gradient)
    # Risk zero must suppress every process/intercept correction. Targets never
    # enter these calls and no model is re-estimated by this audit.
    np.testing.assert_array_equal(cal.correction(np.zeros(n),D),np.zeros(n))
    return dict(method=cal.method,n=n,n_high=int(high.sum()),cap=cap,metadata_max_error=maximum,kkt_absolute=kkt,kkt_relative=kkt/scale),np.maximum(0.,p+clipped)


def run():
    assert (OUT/'experiment_complete.json').exists()
    done=a.read(OUT/'experiment_complete.json');protocol=a.read(OUT/'protocol_before_fitting.json')['protocol'];frozen=a.read(OUT/'inner_selection_frozen.json')
    assert done['completed'] and protocol['feature_names']==NAMES and protocol['original_p_uses_only_first26']
    assert protocol['no_outer_selection'] and protocol['no_test_score'] and protocol['old_GAN_qualification_unchanged']
    assert frozen['protocol_sha256']==a.sha(OUT/'protocol_before_fitting.json')
    repair=a.read(OUT/'implementation_repair.json') if (OUT/'implementation_repair.json').exists() else None
    snapshot=OUT/(repair['actual_final_code_snapshot'] if repair else 'code_snapshot')
    snapshot_hashes={}
    for source in snapshot.iterdir():
        assert a.sha(source)==a.sha(ROOT/source.name);snapshot_hashes[source.name]=a.sha(source)
    if repair:
        assert repair['scientific_protocol_unchanged'] and repair['old_snapshot_preserved'] and repair['model_hyperparameters_unchanged']
        assert repair['outer_predictions_before_second_repair']==0
        assert repair['real_regressor_fits_already_completed']==repair['risk_gate_fits_already_completed']==2
        assert repair['extra_scalar_calibration_attempts_before_record_failures']==2
        assert (OUT/'code_snapshot').exists() and (OUT/'code_snapshot_repaired').exists()
        # Only runner record/resume plumbing changed. Frozen numerical helper
        # and old source modules are identical across every preserved snapshot.
        for earlier in ['code_snapshot','code_snapshot_repaired']:
            for name in ['residual_calibration_models.py','run_quantile_tail_optimization.py','high_concentration_models.py']:
                assert a.sha(OUT/earlier/name)==snapshot_hashes[name]
    prior_sources=0
    for older in ['quantile_tail_optimization_20261014','asymmetric_tail_optimization_20261014']:
        report=a.read(ROOT/'outputs'/older/'integrity_audit.json');assert report['verified']
        assert all(a.sha(path)==value for path,value in report['sources_sha256'].items());prior_sources+=len(report['sources_sha256'])
    qprotocol=a.read(a.OUT/'protocol_before_fitting.json')['protocol'];assert a.sha(a.SOURCE)==qprotocol['source_sha256']
    d=data('2022-02-28');manifest=a.read(OUT/'oof_manifest.json');oof_count=0;prediction_max=metric_max=0.;cal_checks=[];model_checks=[]
    assert len(manifest)==5 and sum(v['new_regressor_fits'] for v in manifest)==2 and sum(v['new_risk_gate_fits'] for v in manifest)==2
    for record in manifest:
        year=record['year'];start=pd.Timestamp(f'{year}-03-01');end=start+pd.DateOffset(years=1)-pd.Timedelta(days=1)
        train=d.iloc[7:].loc[d.iloc[7:].date.lt(start)];val=d.loc[d.date.between(start,end)];x=val[a.NAMES].to_numpy(float)
        assert record['n_train']==len(train) and record['n_holdout']==len(val)
        assert record['train_end']==str(train.date.max().date()) and record['holdout_start']==str(start.date()) and record['holdout_end']==str(end.date())
        folder=OUT/'oof'/f'year_{year}';risk=load(folder/'risk.joblib');g=risk.predict_proba(x)[:,1]
        assert risk.n_features_in_==26 and risk.random_state==42 and not risk.early_stopping
        target=(train.PM25.to_numpy()>75).astype(float);rate=target.mean();expected=np.log(rate/(1-rate))
        same(risk._baseline_prediction.ravel()[0],expected)
        if record['source_model']:
            source=Path(record['source_model']);assert a.sha(source)==record['source_sha256'];reference=load(source)['model']
            if year!=2018:assert a.semantic_hash(risk)==a.semantic_hash(reference.gate)
        for route in ['gate','blend']:
            blob=load(folder/route/'predictor.joblib');model=blob['model'];saved=a.csv(folder/route/'predictions.csv')
            assert blob['feature_names']==model.feature_names==a.NAMES
            assert model.spec['mode']==route and model.spec['scheme']=='flat_8'
            assert (model.spec['power']==1.) if route=='gate' else (model.spec['alpha']==.5)
            assert a.semantic_hash(model.gate)==a.semantic_hash(risk) if route=='gate' else model.gate is None
            p=model.predict(x);D=process(val,p)
            assert saved.date.tolist()==val.date.dt.strftime('%Y-%m-%d').tolist()
            np.testing.assert_array_equal(saved.observed.to_numpy(),val.PM25.to_numpy())
            prediction_max=max(prediction_max,same(saved.predicted,p),same(saved.risk,g),same(saved[D_NAMES],D))
            if year==2017:
                w=np.where(train.PM25.to_numpy()>75,8.,1.);w/=w.mean()
                same(model.base._baseline_prediction.ravel()[0],train.PM25.mean())
                same(model.tail._baseline_prediction.ravel()[0],np.average(train.PM25.to_numpy(),weights=w))
                assert model.base.random_state==model.tail.random_state==42 and model.base.loss==model.tail.loss=='squared_error'
            else:
                assert a.semantic_hash(model.base)==a.semantic_hash(reference.base) and a.semantic_hash(model.tail)==a.semantic_hash(reference.tail)
            source=a.OUT/'inner'/f'year_{year}'/model.spec['id']/'squared_error/predictions.csv'
            if source.exists():np.testing.assert_array_equal(p,a.csv(source).predicted_pm25.to_numpy())
            oof_count+=1;model_checks.append(dict(stage='OOF',year=year,route=route,rows=len(val),prediction_error=0.))
    inner=a.csv(OUT/'inner_metrics.csv');comparisons=a.csv(OUT/'inner_comparisons.csv');metric_map={}
    assert len(inner)==32
    for year in range(2018,2022):
        for route in ['gate','blend']:
            source=pool(route,year-1);validation=a.csv(OUT/'oof'/f'year_{year}'/route/'predictions.csv')
            assert pd.to_datetime(source.date).max()<pd.to_datetime(validation.date).min()
            for objective in ['uncalibrated']+list(METHODS):
                folder=OUT/'inner'/f'year_{year}'/route/objective;saved=a.csv(folder/'predictions.csv')
                assert saved.date.tolist()==validation.date.tolist();np.testing.assert_array_equal(saved.observed_pm25,validation.observed)
                if objective=='uncalibrated':p=validation.predicted.to_numpy()
                else:
                    cal=load(folder/'calibrator.joblib');assert cal.method==METHODS[objective]
                    audit=a.read(folder/'fit_audit.json');result,_=check_calibrator(cal,audit,source);result.update(stage='inner',year=year,route=route,objective=objective);cal_checks.append(result)
                    D=validation[D_NAMES].to_numpy();g=validation.risk.to_numpy();p0=validation.predicted.to_numpy()
                    design=g[:,None]*np.c_[np.ones(len(g)),(D-cal.process_mean)/cal.process_std]
                    correction=np.clip(design@cal.coefficients if cal.enabled else np.zeros(len(g)),-cal.cap,cal.cap);p=np.maximum(0.,p0+correction)
                prediction_max=max(prediction_max,same(saved.predicted_pm25,p))
                metric=a.independent_metrics(validation.observed.to_numpy(),p);metric_map[(year,route,objective)]=metric
                row=inner.loc[inner.year.eq(year)&inner.route.eq(route)&inner.objective.eq(objective)];assert len(row)==1
                metric_max=max(metric_max,a.compare_metrics(metric,row.iloc[0]))
    decisions=[];guard_rows=[];guards=protocol['annual_guards']
    for fold,(_,_,years) in protocol['folds'].items():
        route='blend' if fold=='historical_2020' else 'gate';eligible=[]
        for method in METHODS:
            passes=[];ranks=[]
            for year in years:
                old,new=[metric_map[(year,route,objective)] for objective in ['uncalibrated',method]]
                ratios=dict(high_ratio=new['rmse_pollution']/old['rmse_pollution'],bias_ratio=abs(new['bias_pollution'])/max(abs(old['bias_pollution']),1e-8),
                    all_ratio=new['rmse_all']/old['rmse_all'],clean_ratio=new['rmse_clean']/old['rmse_clean'],sign_change=new['sign_imbalance_pollution']-old['sign_imbalance_pollution'])
                bias=abs(new['bias_pollution'])<=abs(old['bias_pollution']) if abs(old['bias_pollution'])<1 else ratios['bias_ratio']<=guards['high_absbias_max']
                passed=bool(ratios['high_ratio']<=guards['high_rmse_max'] and bias and ratios['all_ratio']<=guards['overall_max'] and ratios['clean_ratio']<=guards['clean_max'] and ratios['sign_change']<=1e-12)
                row=comparisons.loc[comparisons.fold.eq(fold)&comparisons.year.eq(year)&comparisons.method.eq(method)];assert len(row)==1 and bool(row.iloc[0].passed)==passed
                metric_max=max(metric_max,a.compare_metrics(ratios,row.iloc[0]));passes.append(passed);ranks.append(.6*ratios['high_ratio']+.3*ratios['bias_ratio']+.1*ratios['all_ratio'])
                guard_rows.append(dict(fold=fold,year=year,method=method,passed=passed,**ratios))
            if all(passes):eligible.append((float(np.mean(ranks)),method))
        selected=min(eligible)[1] if eligible else 'uncalibrated';decision=frozen['decisions'][fold]
        assert decision['selected']==selected and decision['route']==route and decision['eligible']==[list(v) for v in eligible]
        decisions.append(dict(fold=fold,selected=selected,eligible=eligible,exact=True))
    # Only now open outer records, after reconstructing every training decision.
    d=data('2023-08-31');outer=a.csv(OUT/'validation_metrics.csv');bins=a.csv(OUT/'concentration_bin_metrics.csv');bins_max=0.;model_count=0;aliases=0;realseed={}
    assert len(outer)==done['prediction_rows']==180 and len(bins)==done['bin_rows']==900
    for fold,(end,val_end,years) in protocol['folds'].items():
        route=frozen['decisions'][fold]['route'];source=pool(route,max(years));assert pd.to_datetime(source.date).max()==pd.Timestamp(end)
        cals={}
        for method in METHODS:
            folder=OUT/f'fold_{fold}'/'calibrators';cal=load(folder/f'{method}.joblib');audit=a.read(folder/f'{method}_audit.json')
            result,_=check_calibrator(cal,audit,source);result.update(stage='outer_final',fold=fold,objective=method);cal_checks.append(result);cals[method]=cal
        if fold=='historical_2020':risk=load(OUT/'oof/year_2020/risk.joblib')
        else:risk=load(a.HIGH/f'fold_{fold}'/'seed_42/environment_history_26/real_only/guarded/predictor.joblib')['model'].gate
        val=d.loc[d.date.gt(end)&d.date.le(val_end)];x=val[NAMES].to_numpy(float);y=val.PM25.to_numpy();g=risk.predict_proba(x[:,:26])[:,1]
        for seed in protocol['seeds']:
            for arm in protocol['arms']:
                oldfolder=a.HIGH/f'fold_{fold}'/f'seed_{seed}'/'environment_history_26/real_only/guarded' if arm=='real_only' else a.ALIGN/f'fold_{fold}'/f'seed_{seed}'/'predictors'/arm/'weight_0.25/history26_guarded'
                original=load(oldfolder/'predictor.joblib')['model'];p0=original.predict(x[:,:26]);D=process(val,p0)
                np.testing.assert_array_equal(p0,a.csv(oldfolder/'predictions.csv').predicted_pm25.to_numpy())
                predictions={};models={}
                for objective in OBJECTIVES:
                    chosen=frozen['decisions'][fold]['selected'] if objective=='training_selected' else objective
                    folder=OUT/f'fold_{fold}'/f'seed_{seed}'/arm/objective;blob=load(folder/'predictor.joblib');model=blob['model'];models[objective]=model
                    assert blob['selected']==chosen and blob['feature_names']==(a.NAMES if chosen=='uncalibrated' else NAMES)
                    if chosen=='uncalibrated':
                        assert a.semantic_hash(model)==a.semantic_hash(original);p=p0
                    else:
                        assert a.semantic_hash(model.original)==a.semantic_hash(original) and a.semantic_hash(model.risk_gate)==a.semantic_hash(risk)
                        assert a.semantic_hash(model.calibrator)==a.semantic_hash(cals[chosen])
                        cal=cals[chosen];design=g[:,None]*np.c_[np.ones(len(g)),(D-cal.process_mean)/cal.process_std]
                        raw=design@cal.coefficients if cal.enabled else np.zeros(len(g));correction=np.clip(raw,-cal.cap,cal.cap);p=np.maximum(0.,p0+correction)
                        parts=model.calibration_components(x)
                        prediction_max=max(prediction_max,same(parts['process_features'],D),same(parts['calibration_risk_probability'],g),same(parts['raw_correction'],raw),same(parts['clipped_correction'],correction))
                        p_components=original.predict_components(x[:,:26])
                        for label,values in zip(['original_prediction','base_prediction','tail_prediction','original_gate_probability','original_mixing_fraction'],p_components):prediction_max=max(prediction_max,same(parts[label],values))
                    p_reload=model.predict(val[blob['feature_names']].to_numpy(float));prediction_max=max(prediction_max,same(p_reload,p))
                    saved=a.csv(folder/'predictions.csv');assert saved.date.tolist()==val.date.dt.strftime('%Y-%m-%d').tolist();np.testing.assert_array_equal(saved.observed_pm25,y)
                    for label,values in [('predicted_pm25',p),('original_prediction',p0),('correction',p-p0),('risk_probability',g)]:prediction_max=max(prediction_max,same(saved[label],values))
                    metric=a.independent_metrics(y,p);row=outer.loc[outer.fold.eq(fold)&outer.seed.eq(seed)&outer.arm.eq(arm)&outer.objective.eq(objective)]
                    assert len(row)==1 and row.iloc[0].selected==chosen;metric_max=max(metric_max,a.compare_metrics(metric,row.iloc[0]))
                    for i,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        e=p[(y>lo)&(y<=hi)]-y[(y>lo)&(y<=hi)];b=bins.loc[bins.fold.eq(fold)&bins.seed.eq(seed)&bins.arm.eq(arm)&bins.objective.eq(objective)&bins.bin_index.eq(i)]
                        assert len(b)==1;expected=dict(n=len(e),rmse=float(np.sqrt(np.mean(e*e))) if len(e) else None,bias=float(e.mean()) if len(e) else None)
                        bins_max=max(bins_max,a.compare_metrics(expected,b.iloc[0]))
                    predictions[objective]=p;model_count+=1;model_checks.append(dict(stage='outer',fold=fold,seed=seed,arm=arm,objective=objective,prediction_error=0.))
                    if arm=='real_only':realseed.setdefault((fold,objective),set()).add(a.semantic_hash(model))
                selected=frozen['decisions'][fold]['selected'];np.testing.assert_array_equal(predictions['training_selected'],predictions[selected]);assert a.semantic_hash(models['training_selected'])==a.semantic_hash(models[selected]);aliases+=1
    assert len(cal_checks)==done['inner_calibrator_fits']+done['final_calibrator_fits']==33
    assert done['new_HGB_regressor_fits']==2 and done['new_real_only_risk_gate_fits']==2 and done['new_GAN_fits']==0
    assert all(len(values)==1 for values in realseed.values())
    first=a.read(a.ALIGN/'diagnostics/immutable_first_phase_source_manifest.json')['sha256'];assert all(a.sha(path)==value for path,value in first.items())
    oldscience=a.read(a.FIRST/'runtime_code_sha256_train.json');assert all(a.sha(ROOT/name)==value for name,value in oldscience.items())
    assert all(a.sha(path)==value for path,value in a.SOURCES.items())
    destination=OUT/'diagnostics';destination.mkdir(exist_ok=True)
    pd.DataFrame(cal_checks).to_csv(destination/'independent_calibrator_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(model_checks).to_csv(destination/'independent_model_checks.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(guard_rows).to_csv(destination/'independent_inner_guards.csv',index=False,encoding='utf-8-sig')
    report=dict(verified=True,audit_code_sha256=a.sha(__file__),shared_utility_sha256=a.sha(a.__file__),sources_sha256=a.SOURCES,
        no_fit_function_called=True,no_model_retraining=True,no_GAN_fit=True,no_old_test_target_parse=True,no_old_test_scoring=True,
        original_OOF_concentration_models_reloaded=oof_count,OOF_risk_heads_reloaded=5,inner_calibrator_reloads=24,final_calibrator_reloads=9,
        outer_models_reloaded=model_count,outer_source_models_reloaded=36,concentration_bins_verified=900,
        model_prediction_and_components_max_abs_error=prediction_max,metrics_max_abs_error=metric_max,bin_metrics_max_abs_error=bins_max,
        calibrator_metadata_max_abs_error=max(v['metadata_max_error'] for v in cal_checks),KKT_max_absolute=max(v['kkt_absolute'] for v in cal_checks),KKT_max_relative=max(v['kkt_relative'] for v in cal_checks),
        training_only_cap_scales_weights_and_ridge_lambda_exact=True,scalar_formula_and_ridge_KKT_verified=True,conditional_coefficient_signs_verified=True,zero_risk_correction_exact_zero=True,
        inner_calibration_sources_strictly_before_evaluation=True,final_calibration_sources_end_at_each_training_cutoff=True,
        source_MSE_models_and_predictions_exactly_preserved=True,first_26_features_old_model_and_gate_only=True,
        actual_final_snapshot_sha256=snapshot_hashes,implementation_repairs_verified=repair,
        documented_additional_scalar_fit_attempts_before_record_failure=2 if repair else 0,
        unique_calibrator_fits=33,total_calibrator_fit_attempts_including_documented_record_failures=35 if repair else 33,
        NO2_and_DI_extra_lags_are_real_previous_day_only=True,same_fold_calibrator_and_risk_head_shared_across_four_arms_three_seeds=True,
        same_calibrator_can_give_different_correction_because_gap_depends_on_arm_prediction=True,
        training_selected_alias_count=aliases,inner_choices_reconstructed=decisions,no_outer_or_B_used_for_selection=True,
        new_formal_HGB_regressor_fits=2,new_formal_risk_gate_fits=2,new_formal_GAN_fits=0,new_inner_calibrator_fits=24,new_final_calibrator_fits=9,
        historical2020_risk_head='reused 2020 annual real-prefix gate trained through 2020-02-29, not the 2020 OOF targets',
        previous_q75_and_asymmetric_integrity_sources_verified=prior_sources,first_phase_immutable_files_verified=len(first),old_scientific_code_unchanged=True,
        limitations=['Direction signs constrain residual statistical coefficients, not end-to-end monotonicity, conservation or chemical dynamics.',
                    'Calendar inner/outer years were used in earlier work; evaluation remains exploratory.',
                    'Same-day estimation uses real observed t-1 history; no closed-loop multi-day forecast claim.',
                    'Real-only models are shared seed42 caches, so their three displayed seed rows are not independent replications.'])
    (OUT/'integrity_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['verified','outer_models_reloaded','concentration_bins_verified','model_prediction_and_components_max_abs_error','metrics_max_abs_error','bin_metrics_max_abs_error','KKT_max_absolute','KKT_max_relative','inner_choices_reconstructed']},ensure_ascii=False))


if __name__=='__main__':
    with threadpool_limits(4):run()
