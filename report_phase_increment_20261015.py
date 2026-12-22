"""Report completed phase-increment comparisons; no model fitting/loading/tuning."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_high_concentration_optimization as drawing

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/phase_increment_20261015'
REPORT = OUT/'report'
FIGURES = REPORT/'figures'
FOLDS = ('main','historical_2020','historical_2021')
SEEDS = (42,2026,3407)
ARMS = ('real_only','bootstrap','parent_epoch100')
FIXED = ('original_hgb','delta_hgb','phase_increment')
OBJECTIVES = (*FIXED,'training_selected')
KEYS = ('fold','seed','arm','objective')
GROUPS = ('fold','arm','objective')
LABELS = dict(original_hgb='原HGB',delta_hgb='直接增量',phase_increment='相位分解',training_selected='训练内选定')
ARM_LABELS = dict(real_only='真实数据',bootstrap='配额重采样',parent_epoch100='物化约束GAN')
FOLD_LABELS = drawing.FOLD_LABELS
COLORS = ('#4D4D4D','#0072B2','#D55E00','#009E73')
MARKERS = ('o','s','^','D')
FLAGS = ('tail_floor_applied','rise_floor_applied','nonrise_floor_applied','nonrise_upper_applied')
METRICS = tuple(f'{m}_{b}' for b in ('all','high','clean','gt115','gt150') for m in ('rmse','bias','below_fraction'))+('peak_prediction','maximum_prediction')
UNIT, MM, HASHES = 'μg·m⁻³',1/25.4,{}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path=Path(path); digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path


def read_csv(path):
    return pd.read_csv(tracked(path),float_precision='round_trip')


def read_json(path):
    return json.loads(tracked(path).read_text(encoding='utf-8'))


def save(name,frame):
    frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,equal_nan=True)
    error=np.abs(np.asarray(a,float)-np.asarray(b,float))
    return float(np.nanmax(error)) if error.size and np.isfinite(error).any() else 0.


def metrics(y,p):
    e=p-y; result={}
    for tag,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75),('gt115',y>115),('gt150',y>150)]:
        ee=e[mask]; result['n_'+tag]=int(mask.sum())
        for name,value in [('rmse',np.sqrt(np.mean(ee**2))),('bias',ee.mean()),('below_fraction',(ee<0).mean())]:
            result[name+'_'+tag]=float(value)
        if tag!='all':result['mae_'+('pollution' if tag=='high' else tag)]=float(abs(ee).mean())
    observed,predicted=y>75,p>75
    tp=int((observed&predicted).sum()); fp=int((~observed&predicted).sum()); fn=int((observed&~predicted).sum())
    result.update(n=len(y),n_pollution=int(observed.sum()),rmse_pollution=result['rmse_high'],bias_pollution=result['bias_high'],
        mae=float(abs(e).mean()),r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
        pollution_precision=tp/(tp+fp) if tp+fp else 0.,pollution_recall=tp/(tp+fn) if tp+fn else 0.,
        pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,n_negative_prediction=int((p<0).sum()),
        largest_5_error_SSE_fraction=float(np.sort(e**2)[-5:].sum()/np.sum(e**2)),
        peak_observed=float(y.max()),peak_prediction=float(p[np.argmax(y)]),maximum_prediction=float(p.max()))
    return result


def verify_formula(frame,mode):
    f=frame; lag=f.observed_lag1.to_numpy(float); error=0.
    tail,raw=f.tail_prediction.to_numpy(float),f.raw_tail_prediction.to_numpy(float)
    if mode=='original_hgb':
        error=max(error,check(tail,raw),check(f.predicted_pm25,f.original_prediction))
        np.testing.assert_array_equal(f.tail_floor_applied,np.zeros(len(f),bool))
    elif mode=='delta_hgb':
        error=max(error,check(raw,lag+f.predicted_increment.to_numpy(float)),check(tail,np.maximum(0,raw)))
        np.testing.assert_array_equal(f.tail_floor_applied.to_numpy(bool),raw<0)
    elif mode=='phase_increment':
        p=f.rise_probability.to_numpy(float); up=f.raw_rise_magnitude.to_numpy(float); down=f.raw_nonrise_magnitude.to_numpy(float)
        assert ((p>=0)&(p<=1)).all()
        up_safe=np.maximum(0,up); down_safe=np.clip(down,0,lag)
        safe=lag+p*up_safe-(1-p)*down_safe
        error=max(error,check(f.rise_magnitude,up_safe),check(f.nonrise_magnitude,down_safe),
            check(raw,lag+p*up-(1-p)*down),check(tail,np.maximum(0,safe)),check(f.predicted_tail_increment,tail-lag))
        for name,truth in [('rise_floor_applied',up<0),('nonrise_floor_applied',down<0),('nonrise_upper_applied',down>lag),
                           ('tail_floor_applied',safe<0),('phase_class_prediction',p>=.5)]:
            np.testing.assert_array_equal(f[name].to_numpy(bool),truth)
    else:raise ValueError(mode)
    if mode!='original_hgb':error=max(error,check(f.predicted_pm25,f.base_prediction+f.mixing_fraction*(tail-f.base_prediction)))
    assert np.isfinite(f.predicted_pm25).all() and (f.predicted_pm25>=0).all()
    return error


def phase_diagnostics(frame):
    y,lag=frame.observed_pm25.to_numpy(float),frame.observed_lag1.to_numpy(float)
    delta=y-lag; truth=(delta>0).astype(int); p=frame.rise_probability.to_numpy(float); pred=p>=.5
    rank=pd.Series(p).rank(method='average').to_numpy(float); n1=int(truth.sum()); n0=len(truth)-n1
    eps=np.finfo(float).eps; safe=np.clip(p,eps,1-eps)
    result=dict(n=len(y),n_rise=n1,n_nonrise=n0,brier_natural=float(np.mean((p-truth)**2)),
        logloss_natural=float(-np.mean(truth*np.log(safe)+(1-truth)*np.log(1-safe))),
        auc_natural=float((rank[truth==1].sum()-n1*(n1+1)/2)/(n1*n0)),accuracy_threshold_0p5=float((pred==truth).mean()),
        true_positive=int((pred&(truth==1)).sum()),false_positive=int((pred&(truth==0)).sum()),
        true_negative=int((~pred&(truth==0)).sum()),false_negative=int((~pred&(truth==1)).sum()),
        rise_magnitude_MAE_on_true_rise=float(abs(frame.rise_magnitude.to_numpy()[truth==1]-delta[truth==1]).mean()),
        nonrise_magnitude_MAE_on_true_nonrise=float(abs(frame.nonrise_magnitude.to_numpy()[truth==0]+delta[truth==0]).mean()))
    for name,mask in [('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        result['n_'+name]=int(mask.sum()); result['mean_probability_'+name]=float(p[mask].mean()) if mask.any() else np.nan
    # Class threshold and the sign of the reconstructed mean increment differ.
    result.update(class_threshold_vs_tail_increment_disagreement=int((pred!=(frame.predicted_tail_increment.to_numpy()>0)).sum()),
        predicted_tail_rise_count=int((frame.predicted_tail_increment>0).sum()),phase_class_rise_count=int(pred.sum()))
    return result


def summarize(rows,fields=METRICS,groups=GROUPS):
    result=[]
    for key,g in rows.groupby(list(groups),sort=False):
        r=dict(zip(groups,key)); r.update(display_seed_slots=len(g),independent_models=1 if r.get('arm')=='real_only' else len(g))
        for field in fields:r[field+'_mean']=float(g[field].mean()); r[field+'_sd']=float(g[field].std(ddof=1))
        result.append(r)
    return pd.DataFrame(result)


def inner_audit(frozen):
    table=read_csv(OUT/'inner_metrics.csv'); source_diagnostics=read_csv(OUT/'inner_phase_classifier_diagnostics.csv')
    assert len(table)==15 and len(source_diagnostics)==5
    error=formula_error=diagnostic_error=0.
    for row in table.itertuples():
        f=read_csv(row.predictions_path); formula_error=max(formula_error,verify_formula(f,row.candidate))
        for name,value in metrics(f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float)).items():
            if name in table:error=max(error,check(value,getattr(row,name)))
        if row.candidate=='phase_increment':
            ref=source_diagnostics.loc[source_diagnostics.year.eq(row.year)&source_diagnostics.spec_id.eq(row.spec_id)]
            assert len(ref)==1
            for name,value in phase_diagnostics(f).items():
                if name in source_diagnostics:diagnostic_error=max(diagnostic_error,check(value,ref.iloc[0][name]))
    guard_rows=[]
    for fold in FOLDS:
        d=frozen['decisions'][fold]; eligible=[]
        for c in d['comparisons']:
            outcomes=[]
            for year in d['inner_years']:
                g=table.loc[table.year.eq(year)&table.spec_id.eq(d['spec']['id'])].set_index('candidate')
                old,new=g.loc['original_hgb'],g.loc[c['candidate']]; ob,nb=abs(old.bias_high),abs(new.bias_high)
                r=dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),overall_ratio=float(new.rmse_all/old.rmse_all),
                    clean_ratio=float(new.rmse_clean/old.rmse_clean),abs_bias_ratio=float(nb/ob) if ob>=1 else None,
                    near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True)
                outcomes.append(r); guard_rows.append(dict(fold=fold,candidate=c['candidate'],selected=d['selected_candidate'],**r))
            mh=float(np.mean([r['high_ratio'] for r in outcomes])); ma=float(np.mean([r['overall_ratio'] for r in outcomes]))
            biases=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]; mb=float(np.mean(biases)) if biases else 1.
            passed=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if biases else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            assert passed==c['eligible']; check([mh,ma,mb],[c['mean_high_ratio'],c['mean_overall_ratio'],c['mean_abs_bias_ratio']])
            if passed:eligible.append((.6*mh+.3*mb+.1*ma,c['candidate']))
        chosen=min(eligible)[1] if eligible else 'original_hgb'
        assert chosen==d['selected_candidate'] and d['fallback']==(not eligible)
    save('inner_metrics_all_15_rows.csv',table); save('inner_phase_classifier_diagnostics_all_5_routes.csv',source_diagnostics)
    save('chronological_inner_guards_all_candidates_all_years.csv',pd.DataFrame(guard_rows))
    return dict(inner_metric_maximum_difference=error,inner_formula_maximum_difference=formula_error,
        inner_classifier_maximum_difference=diagnostic_error,inner_selection_independently_recomputed=True)


def completed_data():
    done=read_json(OUT/'experiment_complete.json'); protocol=read_json(OUT/'protocol_before_fitting.json'); frozen=read_json(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['total_actual_new_fits']==100 and done['actual_new_regressor_fits']==75 and done['actual_new_phase_classifier_fits']==25
    assert done['new_GAN_fits']==done['new_pollution_gate_fits']==0 and done['no_test_scoring'] and not done['old_incumbents_replaced']
    assert frozen['no_outer_data_used'] and protocol['existing_validation_is_exploratory']
    fits=read_csv(OUT/'fit_counts.csv'); bundles=read_json(OUT/'training_bundles.json')
    assert len(fits)==100 and len(bundles)==25 and fits.kind.eq('regressor').sum()==75 and fits.kind.eq('classifier').sum()==25
    checks=inner_audit(frozen)  # Rebuild decisions before reading outer results.
    rows0=read_csv(OUT/'validation_metrics.csv'); bins0=read_csv(OUT/'concentration_bin_metrics.csv'); phases0=read_csv(OUT/'phase_metrics.csv')
    class0=read_csv(OUT/'phase_classifier_diagnostics.csv')
    assert len(rows0)==108 and len(bins0)==540 and len(phases0)==648 and len(class0)==27 and not rows0.duplicated(list(KEYS)).any()
    frames,rows,bins,phases,peaks,safety,dates,class_rows={ },[],[],[],[],[],[],[]
    maxima=dict(metric=0.,bin=0.,phase=0.,formula=0.,classifier=0.,selected=0.,real_alias=0.)
    for fold in FOLDS:
        choice=frozen['decisions'][fold]['selected_candidate']; context=read_csv(OUT/f'fold_{fold}'/'validation_inputs.csv')
        for seed in SEEDS:
            for arm in ARMS:
                for obj in OBJECTIVES:
                    key=(fold,seed,arm,obj); reference=rows0.loc[rows0.fold.eq(fold)&rows0.seed.eq(seed)&rows0.arm.eq(arm)&rows0.objective.eq(obj)]
                    assert len(reference)==1; r=reference.iloc[0]; assert r.selected_candidate==choice
                    f=read_csv(r.predictions_path); frames[key]=f; mode=choice if obj=='training_selected' else obj
                    assert len(f)==(549 if fold=='main' else 365) and f.date.is_unique
                    check(f.observed_pm25,context.PM25); check(f.observed_lag1,context.PM25_lag1); assert f.date.tolist()==context.context_date.tolist()
                    maxima['formula']=max(maxima['formula'],verify_formula(f,mode))
                    original=frames[fold,seed,arm,'original_hgb']
                    pd.testing.assert_frame_equal(f[['base_prediction','gate_probability','mixing_fraction','original_prediction']],original[['base_prediction','gate_probability','mixing_fraction','original_prediction']],check_exact=True)
                    if obj=='training_selected':pd.testing.assert_frame_equal(f,frames[fold,seed,arm,choice],check_exact=True)
                    if arm=='real_only' and seed!=42:pd.testing.assert_frame_equal(f,frames[fold,42,arm,obj],check_exact=True)
                    y,p=f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float); values=metrics(y,p)
                    for name,value in values.items():maxima['metric']=max(maxima['metric'],check(value,r[name]))
                    row={k:r[k] for k in KEYS}; row.update(selected_candidate=choice,n_real=int(r.n_real),n_generated=int(r.n_generated),**values); rows.append(row)
                    imax,ipeak=int(np.argmax(p)),int(np.argmax(y))
                    peaks.append(dict(zip(KEYS,key),maximum_prediction_date=f.date.iloc[imax],maximum_prediction=float(p[imax]),
                        observed_at_maximum_prediction=float(y[imax]),error_at_maximum_prediction=float(p[imax]-y[imax]),
                        maximum_observation_date=f.date.iloc[ipeak],maximum_observation=float(y[ipeak]),prediction_at_maximum_observation=float(p[ipeak]),
                        error_at_maximum_observation=float(p[ipeak]-y[ipeak]),same_maximum_date=imax==ipeak))
                    flags={name:f[name].to_numpy(bool) if name in f else np.zeros(len(f),bool) for name in FLAGS}
                    safety.append(dict(zip(KEYS,key),**{name:int(mask.sum()) for name,mask in flags.items()},
                        raw_tail_min=float(f.raw_tail_prediction.min()),tail_min=float(f.tail_prediction.min()),maximum_prediction=float(p.max())))
                    flagged=np.logical_or.reduce(list(flags.values()))
                    if flagged.any():dates.append(f.loc[flagged].assign(fold=fold,seed=seed,arm=arm,objective=obj))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi); e=p[mask]-y[mask]
                        val=dict(bin_index=index,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,bias=float(e.mean()) if len(e) else np.nan)
                        ref=bins0.loc[bins0.fold.eq(fold)&bins0.seed.eq(seed)&bins0.arm.eq(arm)&bins0.objective.eq(obj)&bins0.bin_index.eq(index)]; assert len(ref)==1
                        for name in ('n','rmse','bias'):maxima['bin']=max(maxima['bin'],check(val[name],ref.iloc[0][name]))
                        bins.append(dict(zip(KEYS,key),**val))
                    change=y-f.observed_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(y),bool)),('high',y>75)]:
                            mask=pmask&bmask; e=p[mask]-y[mask]
                            val=dict(phase=phase,band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                                bias=float(e.mean()) if len(e) else np.nan,mae=float(abs(e).mean()) if len(e) else np.nan)
                            ref=phases0.loc[phases0.fold.eq(fold)&phases0.seed.eq(seed)&phases0.arm.eq(arm)&phases0.objective.eq(obj)&phases0.phase.eq(phase)&phases0.band.eq(band)]; assert len(ref)==1
                            for name in ('n','rmse','bias','mae'):maxima['phase']=max(maxima['phase'],check(val[name],ref.iloc[0][name]))
                            phases.append(dict(zip(KEYS,key),**val))
                    if obj=='phase_increment':
                        values=phase_diagnostics(f); ref=class0.loc[class0.fold.eq(fold)&class0.seed.eq(seed)&class0.arm.eq(arm)]; assert len(ref)==1
                        for name,value in values.items():
                            if name in class0:maxima['classifier']=max(maxima['classifier'],check(value,ref.iloc[0][name]))
                        class_rows.append(dict(fold=fold,seed=seed,arm=arm,**values))
    rows,bins,phases,class_rows=map(pd.DataFrame,(rows,bins,phases,class_rows))
    save('all_108_prediction_configurations_per_seed.csv',rows); save('all_540_concentration_bins_per_seed.csv',bins); save('all_648_posthoc_phase_rows_per_seed.csv',phases)
    save('all_108_maximum_prediction_day_vs_maximum_observation_day.csv',pd.DataFrame(peaks)); save('actual_fit_counts_100.csv',fits)
    save('all_108_prediction_protection_counts.csv',pd.DataFrame(safety)); save('all_prediction_protection_flagged_dates.csv',pd.concat(dates,ignore_index=True) if dates else pd.DataFrame(columns=[*KEYS,'date',*FLAGS]))
    save('all_27_phase_classifier_and_magnitude_diagnostics_per_seed.csv',class_rows)
    checks.update({f'maximum_{k}_difference':v for k,v in maxima.items()})
    checks.update(prediction_files_recomputed=108,bin_rows_recomputed=540,phase_rows_recomputed=648,classifier_rows_recomputed=27,
        base_pollution_gate_fraction_original_predictions_exact=True,selected_aliases_exact=True,real_only_aliases_exact=True,
        guarded_phase_amplitudes_and_delta_reconstruction_verified=True,class_threshold_and_tail_increment_distinguished=True,
        no_upper_prediction_clamp=True,no_model_fit_or_model_loading_in_report=True)
    return rows,bins,phases,class_rows,frames,protocol,frozen,done,checks,pd.DataFrame(safety)


def contrasts(rows):
    paired=[]; increments=[]
    for (fold,seed,arm),g in rows.groupby(['fold','seed','arm'],sort=False):
        g=g.set_index('objective')
        for obj in OBJECTIVES[1:]:
            r=dict(fold=fold,seed=seed,arm=arm,objective=obj)
            for field in METRICS:
                r[field+'_difference']=float(g.loc[obj,field]-g.loc['original_hgb',field])
                if field.startswith('rmse'):r[field+'_change_pct']=float(100*(g.loc[obj,field]/g.loc['original_hgb',field]-1))
            paired.append(r)
    paired=pd.DataFrame(paired); save('new_vs_same_arm_original_per_seed.csv',paired)
    save('new_vs_same_arm_original_mean_sd.csv',summarize(paired,[c for c in paired if c not in KEYS]))
    for (fold,seed,obj),g in rows.groupby(['fold','seed','objective'],sort=False):
        g=g.set_index('arm')
        for ref in ('real_only','bootstrap'):
            r=dict(fold=fold,seed=seed,objective=obj,reference=ref)
            for field in METRICS:r[field+'_difference']=float(g.loc['parent_epoch100',field]-g.loc[ref,field])
            increments.append(r)
    increments=pd.DataFrame(increments); save('GAN_vs_matched_real_and_bootstrap_per_seed.csv',increments)
    fields=[c for c in increments if c not in ('fold','seed','objective','reference')]
    save('GAN_vs_matched_real_and_bootstrap_mean_sd.csv',summarize(increments,fields,('fold','objective','reference')))


def endpoint_diagnostic_audit(frames):
    folder=OUT/'endpoint_diagnostics'; audit=read_json(folder/'diagnostic_audit.json')
    assert audit['verified'] and audit['new_fits']==0 and audit['outcome_aware'] and audit['not_achievable_performance']
    for path,digest in audit['source_sha256'].items():assert sha(tracked(path))==digest
    trace=read_csv(folder/'all_dates_fixed_endpoint_trace.csv'); bands=read_csv(folder/'fixed_endpoint_bounds_by_band.csv')
    bins=read_csv(folder/'fixed_endpoint_bounds_by_bin.csv'); peaks=read_csv(folder/'actual_highest_day_endpoint_trace.csv')
    assert len(trace)==11511 and len(bands)==108 and len(bins)==135 and len(peaks)==27
    maximum=0.
    for (fold,seed,arm),g in trace.groupby(['fold','seed','arm'],sort=False):
        f=frames[fold,seed,arm,'phase_increment']; assert g.date.tolist()==f.date.tolist()
        y=f.observed_pm25.to_numpy(float); lag=f.observed_lag1.to_numpy(float); p=f.rise_probability.to_numpy(float)
        base=f.base_prediction.to_numpy(float); fraction=f.mixing_fraction.to_numpy(float)
        low=base+fraction*(lag-f.nonrise_magnitude.to_numpy(float)-base)
        high=base+fraction*(lag+f.rise_magnitude.to_numpy(float)-base)
        pred=low+p*(high-low); known=np.where(y>lag,high,low); oracle=np.clip(y,low,high)
        for name,value in [('lower_endpoint',low),('upper_endpoint',high),('learned_prediction',pred),
                           ('true_phase_counterfactual',known),('outcome_projection_lower_bound',oracle)]:
            maximum=max(maximum,check(g[name],value))
        assert (abs(oracle-y)<=abs(pred-y)+1e-10).all()
        for band,mask in [('all',np.ones(len(y),bool)),('high',y>75),('gt115',y>115),('gt150',y>150)]:
            r=bands.loc[bands.fold.eq(fold)&bands.seed.eq(seed)&bands.arm.eq(arm)&bands.band.eq(band)]; assert len(r)==1
            values=dict(n=int(mask.sum()),n_above_upper=int((y[mask]>high[mask]).sum()),n_below_lower=int((y[mask]<low[mask]).sum()),
                learned_rmse=float(np.sqrt(np.mean((pred[mask]-y[mask])**2))),known_phase_counterfactual_rmse=float(np.sqrt(np.mean((known[mask]-y[mask])**2))),
                interval_oracle_rmse_lower_bound=float(np.sqrt(np.mean((oracle[mask]-y[mask])**2))))
            for name,value in values.items():maximum=max(maximum,check(r.iloc[0][name],value))
        peak=int(np.argmax(y)); r=peaks.loc[peaks.fold.eq(fold)&peaks.seed.eq(seed)&peaks.arm.eq(arm)]; assert len(r)==1
        assert r.date.iloc[0]==f.date.iloc[peak]
        maximum=max(maximum,check(r.upper_endpoint.iloc[0],high[peak]))
    save('diagnostic_only_fixed_endpoint_bounds_by_band_per_seed.csv',bands)
    save('diagnostic_only_fixed_endpoint_bounds_by_bin_per_seed.csv',bins)
    save('diagnostic_only_actual_highest_day_endpoint_trace_per_seed.csv',peaks)
    fields=['n','n_above_upper','n_below_lower','learned_rmse','known_phase_counterfactual_rmse','interval_oracle_rmse_lower_bound']
    summary=summarize(bands,fields,('fold','arm','band')); save('diagnostic_only_fixed_endpoint_bounds_three_seed_mean_sd.csv',summary)
    peak_fields=['observed_pm25','learned_prediction','lower_endpoint','upper_endpoint','above_upper_gap']
    peak_summary=summarize(peaks,peak_fields,('fold','arm')); save('diagnostic_only_highest_day_endpoint_three_seed_mean_sd.csv',peak_summary)
    part=peak_summary.loc[peak_summary.arm.eq('parent_epoch100')].copy(); part['验证期']=part.fold.map(FOLD_LABELS)
    peak_table=display_table(part,['验证期','observed_pm25_mean','learned_prediction_mean','upper_endpoint_mean','above_upper_gap_mean'],
        dict(observed_pm25_mean='真实最高日观测',learned_prediction_mean='模型预测',upper_endpoint_mean='固定专家p=1最大输出',above_upper_gap_mean='观测超过最大输出'))
    part=summary.loc[summary.arm.eq('parent_epoch100')&summary.band.isin(['high','gt150'])].copy(); part['验证期']=part.fold.map(FOLD_LABELS); part['范围']=part.band.map(dict(high='>75',gt150='>150'))
    bound_table=display_table(part,['验证期','范围','n_mean','n_above_upper_mean','interval_oracle_rmse_lower_bound_mean'],
        dict(n_mean='日数',n_above_upper_mean='超过上端点日数（种子均值）',interval_oracle_rmse_lower_bound_mean='事后区间投影RMSE下界'))
    main=peak_summary.set_index(['fold','arm']).loc[('main','parent_epoch100')]
    text=f"""
## 固定专家端点的事后界限诊断（不属于可用模型表现）

固定已训练幅度专家，任取p∈[0,1]，最终预测只能位于[base+fraction×(lag1−down−base), base+fraction×(lag1+up−base)]。上端点是p=1时的最大输出。主验证期真实最高日观测231.2，而GAN臂三个来源的该上端点均值为{main.upper_endpoint_mean:.2f}，超过该端点的缺口均值为{main.above_upper_gap_mean:.2f}。因此，仅改变概率、保持专家幅度与原路由固定，不能补全这一天的峰值；这不等于证明所有相位方法无效。

{peak_table}

下表把当日观测事后投影到每一天的固定端点区间。该投影使用真实目标，是任意概率在这些固定专家下可达到误差的数学下界，**不是可实现预测效果、真实泛化性能或新的候选模型**，不进入模型结果表或筛选。

{bound_table}

真相位反事实则使用当日观测阶段选p=1或0，同样不可部署，也不等于区间投影最优概率；逐seed表单独保存。全部诊断0拟合、未改变训练内选择、概率阈值、专家或物化规则。
"""
    return text,dict(endpoint_diagnostic_configurations_recomputed=27,endpoint_diagnostic_date_rows=11511,
        maximum_endpoint_diagnostic_difference=maximum,endpoint_bounds_are_outcome_aware_not_model_performance=True)


def figure_metrics(summary,phases,frozen):
    fig,axes=plt.subplots(4,3,figsize=(180*MM,180*MM),sharex=True,sharey='row')
    fig.subplots_adjust(left=.105,right=.985,top=.88,bottom=.065,wspace=.17,hspace=.20)
    labels=('>75 RMSE/('+UNIT+')','≤75 RMSE/('+UNIT+')','>75上升日RMSE/('+UNIT+')','>75下降日RMSE/('+UNIT+')')
    for i,label in enumerate(labels):
        maximum=0.
        for j,fold in enumerate(FOLDS):
            ax=axes[i,j]
            for k,obj in enumerate(OBJECTIVES):
                if i<2:
                    field=('rmse_high','rmse_clean')[i]; g=summary.loc[summary.fold.eq(fold)&summary.objective.eq(obj)].set_index('arm').loc[list(ARMS)]
                else:
                    field='rmse'; phase=('rise','fall')[i-2]
                    g=phases.loc[phases.fold.eq(fold)&phases.objective.eq(obj)&phases.phase.eq(phase)&phases.band.eq('high')].set_index('arm').loc[list(ARMS)]
                mean,sd=g[field+'_mean'].to_numpy(float),g[field+'_sd'].to_numpy(float); maximum=max(maximum,float((mean+sd).max()))
                ax.errorbar(np.arange(3)+(k-1.5)*.095,mean,yerr=sd,color=COLORS[k],marker=MARKERS[k],linestyle='none',
                    markerfacecolor='white',markersize=2.7,markeredgewidth=.6,elinewidth=.55,capsize=1.1,capthick=.5)
            if i==0:ax.set_title(FOLD_LABELS[fold]+'\n选定：'+LABELS[frozen['decisions'][fold]['selected_candidate']],fontsize=7,pad=5)
            if j==0:ax.set_ylabel(label,labelpad=3)
            ax.text(.025,.98,chr(97+i*3+j)+'.',transform=ax.transAxes,va='top',fontsize=7)
            ax.set_xticks(np.arange(3),['真实','重采样','GAN']); ax.set_xlim(-.35,2.35); drawing.open_axes(ax)
        axes[i,0].set_ylim(0,maximum*1.16)
    handles=[Line2D([],[],color=c,marker=m,markerfacecolor='white',linestyle='none',markersize=3,label=LABELS[o]) for o,c,m in zip(OBJECTIVES,COLORS,MARKERS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.99),ncol=4,columnspacing=1.1,handletextpad=.45,fontsize=7)
    return fig


def figure_scatter(frames):
    fig,axes=plt.subplots(1,3,figsize=(180*MM,76*MM),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.985,top=.86,bottom=.28,wspace=.16)
    values=np.concatenate([frames['main',42,'parent_epoch100',obj][['observed_pm25','predicted_pm25']].to_numpy().ravel() for obj in FIXED])
    upper=max(250,int(np.ceil(values.max()/50)*50)); exported=[]
    for i,obj in enumerate(FIXED):
        ax=axes[i]; f=frames['main',42,'parent_epoch100',obj]; y,p=f.observed_pm25.to_numpy(),f.predicted_pm25.to_numpy(); high=y>75; e=p[high]-y[high]
        ax.scatter(y[~high],p[~high],s=3,color='.68',alpha=.65,linewidths=0)
        ax.scatter(y[high],p[high],s=9,facecolors='none',edgecolors='black',linewidths=.45)
        ax.plot([0,upper],[0,upper],color='black',ls='--',lw=.55); ax.set(xlim=(0,upper),ylim=(0,upper)); ax.set_aspect('equal',adjustable='box')
        ax.set_xticks(np.arange(0,upper+1,50)); ax.set_yticks(np.arange(0,upper+1,50)); ax.set_title(LABELS[obj],fontsize=7,pad=4)
        ax.set_xlabel('观测PM₂.₅/('+UNIT+')',labelpad=3)
        if i==0:ax.set_ylabel('估计PM₂.₅/('+UNIT+')',labelpad=3)
        ax.text(.04,.97,chr(97+i)+'.',transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.15,.96,f'>75 RMSE={np.sqrt(np.mean(e**2)):.2f}\n偏差={e.mean():.2f}',transform=ax.transAxes,va='top',fontsize=6,linespacing=1.05)
        drawing.open_axes(ax); exported.append(f.assign(objective=obj,arm='parent_epoch100',fixed_seed=42))
    handles=[Line2D([],[],marker='o',color='.68',linestyle='none',markersize=3,label='观测≤75'),Line2D([],[],marker='o',color='black',markerfacecolor='white',linestyle='none',markersize=3,label='观测>75'),Line2D([],[],color='black',ls='--',lw=.55,label='1∶1线')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.025),ncol=3,fontsize=7)
    save('main_GAN_seed42_all_three_scatter_predictions.csv',pd.concat(exported,ignore_index=True))
    return fig


def figure_peak(frames):
    fig,ax=plt.subplots(figsize=(180*MM,85*MM)); fig.subplots_adjust(left=.10,right=.985,top=.82,bottom=.22)
    f=frames['main',42,'parent_epoch100','original_hgb']; peak=pd.Timestamp(f.date.iloc[int(f.observed_pm25.argmax())])
    mask=pd.to_datetime(f.date).between(peak-pd.Timedelta(days=5),peak+pd.Timedelta(days=5)); window=f.loc[mask,['date','observed_pm25']].reset_index(drop=True); dates=pd.to_datetime(window.date)
    ax.plot(dates,window.observed_pm25,color='black',lw=1,marker='o',markersize=3,label='观测')
    raw=[]; summaries=[]; maximum=float(window.observed_pm25.max())
    for i,obj in enumerate(FIXED):
        predictions=[]
        for seed in SEEDS:
            z=frames['main',seed,'parent_epoch100',obj].loc[mask].copy(); pd.testing.assert_frame_equal(z[['date','observed_pm25']].reset_index(drop=True),window,check_exact=True)
            predictions.append(z.predicted_pm25.to_numpy(float)); raw.append(z.assign(fold='main',seed=seed,arm='parent_epoch100',objective=obj))
        p=np.stack(predictions); mean=p.mean(axis=0); low=p.min(axis=0); high=p.max(axis=0); maximum=max(maximum,float(high.max()))
        ax.fill_between(dates,low,high,color=COLORS[i],alpha=.13,linewidth=0)
        ax.plot(dates,mean,color=COLORS[i],lw=.9,marker=MARKERS[i],markersize=3,markerfacecolor='white',label=LABELS[obj])
        summaries.append(window.assign(objective=obj,prediction_three_seed_mean=mean,prediction_seed_min=low,prediction_seed_max=high))
    ax.axvline(peak,color='.55',ls='--',lw=.6); ticks=dates.iloc[::2]; ax.set_xticks(ticks,[d.strftime('%m-%d') for d in ticks])
    upper=int(np.ceil(maximum/50)*50); ax.set_ylim(0,upper*1.03); ax.set_yticks(np.arange(0,upper+1,50))
    ax.set_xlabel('日期（2023年）',labelpad=4); ax.set_ylabel('PM₂.₅/('+UNIT+')',labelpad=4)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.26),ncol=4,frameon=False,fontsize=7); drawing.open_axes(ax)
    save('peak_process_all_three_methods_all_seeds.csv',pd.concat(raw,ignore_index=True)); save('peak_process_three_seed_mean_range.csv',pd.concat(summaries,ignore_index=True))
    return fig


def display_table(frame,fields,rename):
    return frame.loc[:,fields].rename(columns=rename).round(3).to_markdown(index=False)


def write_reports(summary,phase_summary,class_summary,rows,frozen,safety,endpoint_text):
    work=summary.copy(); work['验证期']=work.fold.map(FOLD_LABELS); work['数据']=work.arm.map(ARM_LABELS); work['方法']=work.objective.map(LABELS); work['低估比例/%']=100*work.below_fraction_high_mean
    fields=['验证期','数据','方法','rmse_high_mean','rmse_clean_mean','bias_high_mean','低估比例/%','peak_prediction_mean']
    rename=dict(rmse_high_mean='>75 RMSE',rmse_clean_mean='≤75 RMSE',bias_high_mean='>75偏差',peak_prediction_mean='真实最高日预测')
    parent=display_table(work.loc[work.arm.eq('parent_epoch100')],fields,rename)
    choices='；'.join(FOLD_LABELS[f]+'：'+LABELS[frozen['decisions'][f]['selected_candidate']] for f in FOLDS)
    p=summary.loc[summary.arm.eq('parent_epoch100')].set_index(['fold','objective']); main=p.loc['main']
    sentence=f"物化约束GAN臂主验证期，高值RMSE由原HGB的{main.loc['original_hgb','rmse_high_mean']:.2f}变为直接增量的{main.loc['delta_hgb','rmse_high_mean']:.2f}、相位分解的{main.loc['phase_increment','rmse_high_mean']:.2f} μg/m³；普通日分别为{main.loc['original_hgb','rmse_clean_mean']:.2f}、{main.loc['delta_hgb','rmse_clean_mean']:.2f}、{main.loc['phase_increment','rmse_clean_mean']:.2f}。真实最高日观测231.2，三种方法的预测均值分别为{main.loc['original_hgb','peak_prediction_mean']:.2f}、{main.loc['delta_hgb','peak_prediction_mean']:.2f}、{main.loc['phase_increment','peak_prediction_mean']:.2f}。"
    brief=f"""# 尾部增量与相位分解对照

2026-10-15。完成100次新拟合：75个回归器、25个相位分类器，共25个训练bundle；没有新增GAN或原污染风险gate。保存108组外层预测、540个浓度分段和648个事后阶段指标。

{sentence}

{parent}

训练内选定：{choices}。主折训练内选中相位分解，但外层高值误差没有复现训练内改善；训练内选定分支仍如实保留相位分解结果，没有据外层改回原HGB。三个显示种子取均值，真实数据臂同折同方法实际共用一个seed42模型。本轮是已查看验证期上的探索性比较，原正式模型未替换，旧测试期未重新评分。
"""
    phase=phase_summary.loc[phase_summary.arm.eq('parent_epoch100')&phase_summary.band.eq('high')&phase_summary.objective.isin(FIXED)].copy()
    phase['验证期']=phase.fold.map(FOLD_LABELS); phase['方法']=phase.objective.map(LABELS); phase['阶段']=phase.phase.map(dict(rise='上升',fall='下降',unchanged='持平'))
    phase_table=display_table(phase,['验证期','方法','阶段','n_mean','rmse_mean','bias_mean'],dict(n_mean='日数',rmse_mean='RMSE',bias_mean='偏差'))
    cls=class_summary.loc[class_summary.arm.eq('parent_epoch100')].copy(); cls['验证期']=cls.fold.map(FOLD_LABELS)
    class_table=display_table(cls,['验证期','brier_natural_mean','auc_natural_mean','accuracy_threshold_0p5_mean','rise_magnitude_MAE_on_true_rise_mean','nonrise_magnitude_MAE_on_true_nonrise_mean','class_threshold_vs_tail_increment_disagreement_mean'],
        dict(brier_natural_mean='自然验证行Brier',auc_natural_mean='AUC',accuracy_threshold_0p5_mean='p≥0.5准确率',rise_magnitude_MAE_on_true_rise_mean='真实上升组幅度MAE',nonrise_magnitude_MAE_on_true_nonrise_mean='真实非升组幅度MAE',class_threshold_vs_tail_increment_disagreement_mean='分类与尾部增量符号不一致日数'))
    guard_table=[]
    for fold in FOLDS:
        for c in frozen['decisions'][fold]['comparisons']:
            guard_table.append(dict(验证期=FOLD_LABELS[fold],候选=LABELS[c['candidate']],通过=c['eligible'],平均高值RMSE比例=c['mean_high_ratio'],平均绝对高值偏差比例=c['mean_abs_bias_ratio'],评分=c['score']))
    protection=safety.groupby(['objective'],sort=False)[list(FLAGS)].sum().reset_index(); save('protection_counts_sum_over_display_configurations.csv',protection)
    complete=brief+f"""
## 方法与对照

三个固定方法使用同一history26、相同真实行与同一批旧物化约束GAN端点或配额重采样端点。原base、污染gate和路由系数冻结，只替换tail。真实样本在原真实行内按>75加权8倍后归一至总权重Nreal，合成每行0.25。专家分支沿用原子集权重，不做分支内归一或类别平衡。4个内层bundle与21个外层唯一bundle，每个训练一个直接增量HGB、一个相位分类器及两个幅度HGB。真实数据臂的显示种子槽共享一个实际seed42 bundle。

直接增量：tail=max(0,lag1+Δ̂)。相位分解：p=P加权(Δ>0|X)，up=max(0,升幅预测)，down=clip(非升幅预测,0,lag1)，tail=lag1+p×up−(1−p)×down。非升训练组含Δ=0。相位模型的p估计训练加权分布，不能称自然校准概率；自然验证行上的Brier/AUC只是评价方式。p≥0.5的分类与最终tail−lag1正负取决于不同条件，报告分别保存，不能互换。原污染gate与新的上升相位分类器是两个不同对象。

当前真实phase仅作为训练标签及验证后诊断，不是推理输入。合成端点的Δ由生成PM减context_id对应真实lag1计算，未对合成CSV相邻行作差。当前环境为同日输入，历史观测截至t−1，任务是同日浓度估计，不能称盲测次日预报。

旧实验已做过直接delta预测；本轮固定flat8且只替换tail的直接增量是与相位分解相匹配的控制，不能把全部变化归于相位。相位分解增加了统计模型容量，不保证优于单模型，也不构成新物化机理。物化约束沿用原GAN的域/定义、DI/RI方向、峰值及AP精确配额；没有放松验收，没有新增独立污染事件。

## 训练内筛选

每折仅用两个更早真实年度：任一年高值RMSE比例≤1.05，两年均值≤0.98；任一年整体RMSE比例≤1.05、普通日≤1.10；平均绝对高值偏差比例≤0.95。原绝对偏差<1时要求绝对偏差不恶化，并从相对均值排除。全部通过者按0.6高值比例+0.3绝对偏差比例+0.1整体比例排序，字典序打破平局；否则回退原HGB。选择已独立复算后才读外层结果。

{pd.DataFrame(guard_table).round(4).to_markdown(index=False)}

## 全部数据臂

{display_table(work,fields,rename)}

## 高值上升、下降与持平（事后分组）

验证phase由当日观测减前日观测定义：>0上升、<0下降、=0持平。它含当前目标，只作事后诊断，不能据此选择专家或解释为已知的推理阶段。高值误差仍需看RMSE和偏差；点落到1∶1两侧的比例接近50%不能代替预测准确。

{phase_table}

## 相位与幅度诊断

{class_table}

幅度MAE只在对应真实阶段评估；专家推理时均会计算。分类与幅度误差都是描述性诊断，不据此重新调阈值、修改权重或选择外层模型。

## 数值保护、GAN增量与完整性

{protection.to_markdown(index=False)}

以上为全部108显示配置的保护行次数总和，包含真实臂重复槽和选定映射，不能当作独立日期或拟合次数；完整计数和受保护日期另存CSV。直接增量保存tail负值floor；相位模型保存升幅负值floor、非升幅负值floor和非升幅超过lag1的上界保护。该上界约束的是下降幅度，未给PM浓度设置预测上限。

new_vs_same_arm_original表比较同数据臂新旧方法；GAN_vs_matched_real_and_bootstrap表比较同一方法的GAN与真实/重采样，并保留逐seed差值及均值±SD。负的ΔRMSE代表GAN较小，不代表显著性，不能混为方法结构收益。SD是三个来源槽的离散程度，真实臂为重复同一模型，均不是置信区间。

108份预测、540段浓度指标、648阶段指标与27份相位诊断由报告重新计算；路由分解、保护公式、选定映射和真实臂复用逐项检查。所有方法的最大预测日期及其观测、真实最高日期及该日预测均另表保留。>150日期三个折仅3、2、7日，峰值过程是事后个案诊断。报告没有拟合或加载任何模型，也未改变原数据、方案或结果。
"""
    complete+=endpoint_text
    (REPORT/'简短汇报.md').write_text(brief,encoding='utf-8'); (REPORT/'完整结果.md').write_text(complete,encoding='utf-8')
    captions=f"""图1 三个时间验证折、全部三数据臂的尾部直接增量与相位分解对照。四行依次为>75、≤75、高值真实上升组、高值真实下降组RMSE。点和误差棒为三显示来源均值±样本SD。原HGB、直接增量、相位分解三固定方法及训练内选定映射全部保留；{choices}。真实臂共享一个实际seed42模型，重复槽不构成独立重复。上升/下降含当日观测，只为事后诊断。

图2 主验证期物化约束GAN臂固定seed42的三固定方法共同轴散点，使用全部549日，灰点观测≤75 μg/m³，空心点观测>75，虚线为1∶1。各轴等比例且共同上限覆盖全部观测和预测；图内指标为33个高值日的RMSE及平均偏差，没有选择更好的来源种子。训练内选定是既有分支映射，不重复画。

图3 主验证期GAN臂真实最高日2023-01-10前后各5日过程。黑线为观测，其他为三来源逐日预测均值；淡色范围是三个来源的最小—最大，不是置信区间。竖线为真实最高日，纵轴覆盖所有观测和预测。该窗口按事后最高观测确定，只作个案诊断；不能作为新盲测或据此改选方法。

所有图浓度单位μg/m³，物化约束GAN及其验收规则保持。相位概率属于训练加权分布，p≥0.5分类不等同于最终预测增量为正。本轮所有外层表现均属已反复查看验证期上的探索性结果，未替换原正式模型。
"""
    (REPORT/'图注.md').write_text(captions,encoding='utf-8')


def main():
    if not (OUT/'experiment_complete.json').exists():raise RuntimeError('Wait for experiment completion; do not report partial fits.')
    FIGURES.mkdir(parents=True,exist_ok=True)
    rows,bins,phases,class_rows,frames,protocol,frozen,done,checks,safety=completed_data()
    summary=summarize(rows); save('all_36_groups_three_seed_mean_sd.csv',summary)
    phase_summary=summarize(phases,['n','rmse','bias','mae'],('fold','arm','objective','phase','band')); save('all_216_phase_groups_three_seed_mean_sd.csv',phase_summary)
    class_fields=[c for c in class_rows if c not in ('fold','seed','arm')]; class_summary=summarize(class_rows,class_fields,('fold','arm'))
    save('all_9_phase_classifier_groups_three_seed_mean_sd.csv',class_summary)
    contrasts(rows); endpoint_text,endpoint_checks=endpoint_diagnostic_audit(frames); checks.update(endpoint_checks)
    write_reports(summary,phase_summary,class_summary,rows,frozen,safety,endpoint_text)
    drawing.style(); figures=[('Fig01_三验证期尾部增量与相位误差完整对照',figure_metrics(summary,phase_summary,frozen)),
        ('Fig02_主验证期GAN固定种子三方法共同轴散点',figure_scatter(frames)),('Fig03_最高浓度过程时序',figure_peak(frames))]
    dimensions=[]
    for name,fig in figures:
        for ext in ('png','svg'):fig.savefig(FIGURES/(name+'.'+ext),dpi=600)
        dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM)); plt.close(fig)
    tracked(__file__); tracked(drawing.__file__); assert all(sha(path)==digest for path,digest in HASHES.items())
    audit=dict(status='passed',checks=checks,experiment_actual_new_regressor_fits=75,experiment_actual_new_phase_classifier_fits=25,
        experiment_actual_new_GAN_fits=0,experiment_actual_new_pollution_gate_fits=0,report_actual_new_fits=0,report_model_loads=0,
        source_sha256=HASHES,source_files_unchanged=True,output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name not in ('report_integrity_audit.json','agent_visual_review.json')},
        figures=dimensions,font_size_pt=7,raster_dpi=600,pdf_written=False,no_outer_selection=True,no_incumbent_replacement=True,
        independent_real_only_model_per_fold_method=1,visual_review_required=True)
    (REPORT/'report_integrity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status='passed',prediction_files=108,bins=540,phases=648,classifier_diagnostics=27,figures=3,report_fits=0,checks=checks),ensure_ascii=False))


if __name__=='__main__':main()
