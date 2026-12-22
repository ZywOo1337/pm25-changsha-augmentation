"""Recompute and report the completed rise-amplitude ablation; zero model fits.

Only CSV/JSON artifacts are read. No estimator is loaded, fitted, or selected
from outer outcomes. Observed phase/fast-rise groups are posthoc diagnostics.
"""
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

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rise_amplitude_20261015'
PRIOR=ROOT/'outputs/phase_increment_20261015'
REPORT=OUT/'report'
FIGURES=REPORT/'figures'
FOLDS=('main','historical_2020','historical_2021')
SEEDS=(42,2026,3407)
ARMS=('real_only','bootstrap','parent_epoch100')
FIXED=('original_hgb','phase_mse','rise_q75','rise_fast4')
CANDIDATES=FIXED[1:]
OBJECTIVES=(*FIXED,'training_selected')
KEYS=('fold','seed','arm','objective')
GROUPS=('fold','arm','objective')
LABELS=dict(original_hgb='原HGB',phase_mse='原相位',rise_q75='升幅q75',rise_fast4='快速上升重权',training_selected='训练内选定')
ARM_LABELS=dict(real_only='真实数据',bootstrap='配额重采样',parent_epoch100='物化约束GAN')
FOLD_LABELS=drawing.FOLD_LABELS
COLORS=('#4D4D4D','#0072B2','#D55E00','#009E73','#CC79A7')
MARKERS=('o','s','^','D','x')
FLAGS=('tail_floor_applied','rise_floor_applied','nonrise_floor_applied','nonrise_upper_applied')
METRICS=tuple(f'{m}_{b}' for b in ('all','high','clean','gt115','gt150') for m in ('rmse','bias','below_fraction'))+('peak_prediction','maximum_prediction')
MM=1/25.4
UNIT='μg·m⁻³'
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tracked(path):
    path=Path(path).resolve(); digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest
    HASHES[str(path)]=digest
    return path


def read_csv(path):return pd.read_csv(tracked(path),float_precision='round_trip')
def read_json(path):return json.loads(tracked(path).read_text(encoding='utf-8'))
def save(name,frame):frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,equal_nan=True)
    e=np.abs(np.asarray(a,float)-np.asarray(b,float))
    return float(np.nanmax(e)) if e.size and np.isfinite(e).any() else 0.


def metrics(y,p):
    e=p-y; result={}
    for tag,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75),('gt115',y>115),('gt150',y>150)]:
        ee=e[mask]; result['n_'+tag]=int(mask.sum())
        for name,value in [('rmse',np.sqrt(np.mean(ee**2))),('bias',ee.mean()),('below_fraction',(ee<0).mean())]:result[name+'_'+tag]=float(value)
        if tag!='all':result['mae_'+('pollution' if tag=='high' else tag)]=float(abs(ee).mean())
    observed,predicted=y>75,p>75
    tp=int((observed&predicted).sum()); fp=int((~observed&predicted).sum()); fn=int((observed&~predicted).sum())
    result.update(n=len(y),n_pollution=int(observed.sum()),rmse_pollution=result['rmse_high'],bias_pollution=result['bias_high'],
        mae=float(abs(e).mean()),r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),pollution_precision=tp/(tp+fp) if tp+fp else 0.,
        pollution_recall=tp/(tp+fn) if tp+fn else 0.,pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        n_negative_prediction=int((p<0).sum()),largest_5_error_SSE_fraction=float(np.sort(e**2)[-5:].sum()/np.sum(e**2)),
        peak_observed=float(y.max()),peak_prediction=float(p[np.argmax(y)]),maximum_prediction=float(p.max()))
    return result


def verify_formula(f,mode):
    lag=f.observed_lag1.to_numpy(float); tail=f.tail_prediction.to_numpy(float); raw=f.raw_tail_prediction.to_numpy(float); error=0.
    if mode=='original_hgb':
        error=max(check(tail,raw),check(f.predicted_pm25,f.original_prediction))
        np.testing.assert_array_equal(f.tail_floor_applied,np.zeros(len(f),bool))
    else:
        p=f.rise_probability.to_numpy(float); up=f.raw_rise_magnitude.to_numpy(float); down=f.raw_nonrise_magnitude.to_numpy(float)
        assert ((p>=0)&(p<=1)).all()
        safe=lag+p*np.maximum(0,up)-(1-p)*np.clip(down,0,lag)
        error=max(check(f.rise_magnitude,np.maximum(0,up)),check(f.nonrise_magnitude,np.clip(down,0,lag)),
            check(raw,lag+p*up-(1-p)*down),check(tail,np.maximum(0,safe)),check(f.predicted_tail_increment,tail-lag),
            check(f.predicted_pm25,f.base_prediction+f.mixing_fraction*(tail-f.base_prediction)))
        for name,truth in [('rise_floor_applied',up<0),('nonrise_floor_applied',down<0),('nonrise_upper_applied',down>lag),
                           ('tail_floor_applied',safe<0),('phase_class_prediction',p>=.5)]:np.testing.assert_array_equal(f[name].to_numpy(bool),truth)
    assert np.isfinite(f.predicted_pm25).all() and (f.predicted_pm25>=0).all()
    return error


def summarize(frame,fields=METRICS,groups=GROUPS):
    rows=[]
    for key,g in frame.groupby(list(groups),sort=False,dropna=False):
        row=dict(zip(groups,key)); row.update(display_seed_slots=len(g),independent_models=1 if row.get('arm')=='real_only' else len(g))
        for field in fields:row[field+'_mean']=float(g[field].mean()); row[field+'_sd']=float(g[field].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def audit_inner(frozen):
    table=read_csv(OUT/'inner_metrics.csv'); old=read_csv(PRIOR/'inner_metrics.csv')
    assert len(table)==20
    maximum=0.; formula=0.
    for row in table.itertuples():
        f=read_csv(row.predictions_path); formula=max(formula,verify_formula(f,row.candidate))
        for name,value in metrics(f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float)).items():
            if name in table:maximum=max(maximum,check(value,getattr(row,name)))
        if row.candidate in ('original_hgb','phase_mse'):
            prior_name='phase_increment' if row.candidate=='phase_mse' else row.candidate
            prior=old.loc[old.year.eq(row.year)&old.spec_id.eq(row.spec_id)&old.candidate.eq(prior_name)]
            assert len(prior)==1
            pf=read_csv(prior.iloc[0].predictions_path)
            pd.testing.assert_frame_equal(f,pf,check_exact=True)
            for metric in ('rmse_high','rmse_clean','bias_high','rmse_all'):check(getattr(row,metric),prior.iloc[0][metric])
    guards=[]
    for fold in FOLDS:
        decision=frozen['decisions'][fold]; eligible=[]
        assert set(c['candidate'] for c in decision['comparisons'])==set(CANDIDATES)
        for c in decision['comparisons']:
            outcomes=[]
            for year in decision['inner_years']:
                g=table.loc[table.year.eq(year)&table.spec_id.eq(decision['spec']['id'])].set_index('candidate')
                original,new=g.loc['original_hgb'],g.loc[c['candidate']]; ob,nb=abs(original.bias_high),abs(new.bias_high)
                item=dict(year=year,high_ratio=float(new.rmse_high/original.rmse_high),overall_ratio=float(new.rmse_all/original.rmse_all),
                    clean_ratio=float(new.rmse_clean/original.rmse_clean),abs_bias_ratio=float(nb/ob) if ob>=1 else None,
                    near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True)
                outcomes.append(item); guards.append(dict(fold=fold,candidate=c['candidate'],selected=decision['selected_candidate'],**item))
            mh=float(np.mean([r['high_ratio'] for r in outcomes])); ma=float(np.mean([r['overall_ratio'] for r in outcomes]))
            biases=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None]; mb=float(np.mean(biases)) if biases else 1.
            passed=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05
                and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if biases else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            assert passed==c['eligible']; check([mh,ma,mb],[c['mean_high_ratio'],c['mean_overall_ratio'],c['mean_abs_bias_ratio']])
            if passed:eligible.append((.6*mh+.3*mb+.1*ma,c['candidate']))
        assert (min(eligible)[1] if eligible else 'original_hgb')==decision['selected_candidate']
        assert decision['fallback']==(not eligible)
    save('inner_metrics_all_20_rows.csv',table); save('chronological_inner_guards_all_candidates_all_years.csv',pd.DataFrame(guards))
    return dict(inner_metric_maximum_difference=maximum,inner_formula_maximum_difference=formula,
        prior_original_and_phase_inner_predictions_exact=True,inner_selection_independently_recomputed_before_outer_metrics=True)


def audit_thresholds_and_mass(fits):
    values=read_json(OUT/'training_thresholds.json'); assert len(values)==7
    table=[]; threshold_map={}
    for r in values:
        folder=OUT/'inner'/r['key'].replace('inner_','') if r['key'].startswith('inner_') else OUT/('fold_'+r['key'].removeprefix('outer_'))
        real=read_csv(folder/'real_training_inputs.csv'); delta=real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float); positive=delta[delta>0]
        q=float(np.quantile(positive,.90,method='linear')); check(q,r['threshold'])
        assert len(real)==r['n_real'] and len(positive)==r['n_positive'] and int((delta>=q).sum())==r['n_fast']
        assert real.context_date.le(r['train_end']).all() and r['only_real_eligible_training_endpoints']
        table.append({k:v for k,v in r.items() if not k.endswith('sha256')})
        if r['key'].startswith('outer_'):threshold_map[r['key'].removeprefix('outer_')]=q
    masses=[]
    for folder_name in fits.folder.drop_duplicates():
        folder=Path(folder_name); audit=read_json(folder/'training_audit.json')
        real_folder=folder.parent if audit['stage']=='inner' else folder.parents[2]
        real=read_csv(real_folder/'real_training_inputs.csv'); y=real.PM25.to_numpy(float); delta=y-real.PM25_lag1.to_numpy(float)
        w=np.where(y>75,8.,1.); w=w/w.mean(); rise=delta>0; fast=rise&(delta>=audit['threshold']['threshold'])
        scale=float(w[rise].sum()/np.sum(w[rise]*np.where(fast[rise],4.,1.)))
        changed=w.copy(); changed[rise]*=np.where(fast[rise],4.,1.)*scale
        check([w[rise].sum(),changed[rise].sum(),scale],[audit['real_rise_mass_before'],audit['real_rise_mass_after'],audit['real_rise_rescale']])
        assert int(rise.sum())==audit['n_real_rise'] and int(fast.sum())==audit['n_real_fast']
        check([audit['synthetic_mass_before'],audit['synthetic_mass_after']],[audit['n_generated']*.25]*2)
        masses.append(dict(stage=audit['stage'],key=audit['key'],fit_seed=audit['fit_seed'],train_end=audit['train_end'],
            n_real=len(real),n_generated=audit['n_generated'],n_real_rise=int(rise.sum()),n_real_fast=int(fast.sum()),
            threshold=audit['threshold']['threshold'],real_rise_rescale=scale,real_rise_mass_before=float(w[rise].sum()),real_rise_mass_after=float(changed[rise].sum()),
            real_fast_mass_before=float(w[fast].sum()),real_fast_mass_after=float(changed[fast].sum()),
            real_slow_rise_mass_before=float(w[rise&~fast].sum()),real_slow_rise_mass_after=float(changed[rise&~fast].sum()),
            synthetic_mass_before=audit['synthetic_mass_before'],synthetic_mass_after=audit['synthetic_mass_after']))
    assert len(masses)==25
    save('all_7_real_training_q90_threshold_metadata.csv',pd.DataFrame(table)); save('all_25_unique_training_bundles_real_rise_weight_redistribution.csv',pd.DataFrame(masses))
    return threshold_map,pd.DataFrame(table),pd.DataFrame(masses)


def completed_data():
    done=read_json(OUT/'experiment_complete.json'); protocol=read_json(OUT/'protocol_before_fitting.json'); frozen=read_json(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_regressor_fits']==50 and done['new_inner_fits']==8 and done['new_outer_fits']==42
    assert all(done[name]==0 for name in ('new_phase_classifier_fits','new_nonrise_fits','new_base_fits','new_pollution_gate_fits','new_GAN_fits'))
    assert done['threshold_metadata_computations']==7 and done['no_test_scoring'] and done['no_incumbent_replacement']
    assert frozen['no_outer_data_used'] and protocol['existing_validation_is_exploratory']
    assert frozen['inner_metrics_sha256']==sha(OUT/'inner_metrics.csv') and frozen['protocol_sha256']==sha(OUT/'protocol_before_fitting.json')
    fits=read_csv(OUT/'fit_counts.csv'); assert len(fits)==50 and fits.actual_new_fits.sum()==50
    assert fits.stage.eq('inner').sum()==8 and fits.stage.eq('outer').sum()==42
    checks=audit_inner(frozen)  # All guards reproduced before outer metrics are read.
    thresholds,threshold_table,mass_table=audit_thresholds_and_mass(fits)
    rows0=read_csv(OUT/'validation_metrics.csv'); bins0=read_csv(OUT/'concentration_bin_metrics.csv'); phases0=read_csv(OUT/'phase_metrics.csv')
    assert len(rows0)==135 and len(bins0)==675 and len(phases0)==810 and not rows0.duplicated(list(KEYS)).any()
    frames,rows,bins,phases,peaks,safety,protection_dates,fast_rows,false_rows,false_dates={ },[],[],[],[],[],[],[],[],[]
    maxima=dict(metric=0.,formula=0.,bin=0.,phase=0.)
    frozen_names=['rise_probability','raw_nonrise_magnitude','nonrise_magnitude','nonrise_floor_applied','nonrise_upper_applied','phase_class_prediction']
    for fold in FOLDS:
        choice=frozen['decisions'][fold]['selected_candidate']; context=read_csv(OUT/f'fold_{fold}'/'validation_inputs.csv')
        for seed in SEEDS:
            for arm in ARMS:
                prior_phase=read_csv(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm/'phase_increment/predictions.csv')
                prior_original=read_csv(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm/'original_hgb/predictions.csv')
                for obj in OBJECTIVES:
                    key=(fold,seed,arm,obj); ref=rows0.loc[rows0.fold.eq(fold)&rows0.seed.eq(seed)&rows0.arm.eq(arm)&rows0.objective.eq(obj)]
                    assert len(ref)==1; row=ref.iloc[0]; assert row.selected_candidate==choice
                    f=read_csv(row.predictions_path); frames[key]=f; mode=choice if obj=='training_selected' else obj
                    assert len(f)==(549 if fold=='main' else 365) and f.date.is_unique
                    check(f.observed_pm25,context.PM25); check(f.observed_lag1,context.PM25_lag1); assert f.date.tolist()==context.context_date.tolist()
                    maxima['formula']=max(maxima['formula'],verify_formula(f,mode))
                    orig=frames[fold,seed,arm,'original_hgb']
                    pd.testing.assert_frame_equal(f[['base_prediction','gate_probability','mixing_fraction','original_prediction']],orig[['base_prediction','gate_probability','mixing_fraction','original_prediction']],check_exact=True)
                    if mode!='original_hgb':pd.testing.assert_frame_equal(f[frozen_names],prior_phase[frozen_names],check_exact=True)
                    if obj=='original_hgb':pd.testing.assert_frame_equal(f,prior_original,check_exact=True)
                    if obj=='phase_mse':pd.testing.assert_frame_equal(f,prior_phase,check_exact=True)
                    if obj=='training_selected':pd.testing.assert_frame_equal(f,frames[fold,seed,arm,choice],check_exact=True)
                    if arm=='real_only' and seed!=42:pd.testing.assert_frame_equal(f,frames[fold,42,arm,obj],check_exact=True)
                    y,p=f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float); values=metrics(y,p)
                    for name,value in values.items():maxima['metric']=max(maxima['metric'],check(value,row[name]))
                    rows.append(dict(zip(KEYS,key),selected_candidate=choice,n_real=int(row.n_real),n_generated=int(row.n_generated),**values))
                    imax,ipeak=int(np.argmax(p)),int(np.argmax(y)); peak=dict(zip(KEYS,key),maximum_prediction_date=f.date.iloc[imax],maximum_prediction=float(p[imax]),
                        observed_at_maximum_prediction=float(y[imax]),error_at_maximum_prediction=float(p[imax]-y[imax]),maximum_observation_date=f.date.iloc[ipeak],
                        maximum_observation=float(y[ipeak]),prediction_at_maximum_observation=float(p[ipeak]),error_at_maximum_observation=float(p[ipeak]-y[ipeak]),same_maximum_date=imax==ipeak)
                    if mode!='original_hgb':peak.update(actual_peak_phase_probability=float(f.rise_probability.iloc[ipeak]),actual_peak_rise_magnitude=float(f.rise_magnitude.iloc[ipeak]),
                        actual_peak_upper_endpoint_p1=float((f.base_prediction+f.mixing_fraction*(f.observed_lag1+f.rise_magnitude-f.base_prediction)).iloc[ipeak]))
                    peaks.append(peak)
                    flags={name:f[name].to_numpy(bool) if name in f else np.zeros(len(f),bool) for name in FLAGS}
                    safety.append(dict(zip(KEYS,key),**{name:int(mask.sum()) for name,mask in flags.items()},raw_tail_min=float(f.raw_tail_prediction.min()),tail_min=float(f.tail_prediction.min()),maximum_prediction=float(p.max())))
                    flagged=np.logical_or.reduce(list(flags.values()))
                    if flagged.any():protection_dates.append(f.loc[flagged].assign(fold=fold,seed=seed,arm=arm,objective=obj))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi); e=p[mask]-y[mask]
                        val=dict(bin_index=index,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,bias=float(e.mean()) if len(e) else np.nan)
                        b=bins0.loc[bins0.fold.eq(fold)&bins0.seed.eq(seed)&bins0.arm.eq(arm)&bins0.objective.eq(obj)&bins0.bin_index.eq(index)]; assert len(b)==1
                        for name in ('n','rmse','bias'):maxima['bin']=max(maxima['bin'],check(val[name],b.iloc[0][name]))
                        bins.append(dict(zip(KEYS,key),**val))
                    change=y-f.observed_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(y),bool)),('high',y>75)]:
                            mask=pmask&bmask; e=p[mask]-y[mask]
                            val=dict(phase=phase,band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                                bias=float(e.mean()) if len(e) else np.nan,mae=float(abs(e).mean()) if len(e) else np.nan)
                            b=phases0.loc[phases0.fold.eq(fold)&phases0.seed.eq(seed)&phases0.arm.eq(arm)&phases0.objective.eq(obj)&phases0.phase.eq(phase)&phases0.band.eq(band)]; assert len(b)==1
                            for name in ('n','rmse','bias','mae'):maxima['phase']=max(maxima['phase'],check(val[name],b.iloc[0][name]))
                            phases.append(dict(zip(KEYS,key),**val))
                    q=thresholds[fold]
                    for category,mask in [('fast_rise',change>=q),('high_fast_rise',(change>=q)&(y>75)),('positive_nonfast_rise',(change>0)&(change<q)),('fall',change<0),('high_fall',(change<0)&(y>75))]:
                        e=p[mask]-y[mask]
                        val=dict(zip(KEYS,key),category=category,training_q90=q,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                            bias=float(e.mean()) if len(e) else np.nan,mae=float(abs(e).mean()) if len(e) else np.nan)
                        if mode!='original_hgb' and category in ('fast_rise','high_fast_rise','positive_nonfast_rise'):
                            val['rise_magnitude_MAE']=float(abs(f.rise_magnitude.to_numpy()[mask]-change[mask]).mean()) if mask.any() else np.nan
                        fast_rows.append(val)
                    alarm=p>75; high=y>75; fp=alarm&~high; tp=alarm&high; fall=change<0
                    false_rows.append(dict(zip(KEYS,key),n=len(y),n_observed_high=int(high.sum()),n_predicted_high=int(alarm.sum()),true_positive=int(tp.sum()),
                        false_positive=int(fp.sum()),false_negative=int((~alarm&high).sum()),true_negative=int((~alarm&~high).sum()),
                        false_alarm_rate=float(fp.sum()/(~high).sum()),false_discovery_fraction=float(fp.sum()/alarm.sum()) if alarm.any() else 0.,
                        false_positive_on_observed_fall=int((fp&fall).sum()),fall_n=int(fall.sum()),fall_rmse=float(np.sqrt(np.mean((p[fall]-y[fall])**2))),
                        fall_bias=float((p[fall]-y[fall]).mean())))
                    if fp.any():false_dates.append(f.loc[fp].assign(fold=fold,seed=seed,arm=arm,objective=obj,observed_delta=change[fp],observed_fall=fall[fp],false_alarm_threshold=75.))
    rows,bins,phases,peaks,safety,fast_rows,false_rows=map(pd.DataFrame,(rows,bins,phases,peaks,safety,fast_rows,false_rows))
    save('all_135_prediction_configurations_per_seed.csv',rows); save('all_675_concentration_bins_per_seed.csv',bins); save('all_810_posthoc_phase_rows_per_seed.csv',phases)
    save('all_135_maximum_prediction_day_vs_maximum_observation_day.csv',peaks); save('actual_new_regressor_fit_counts_50.csv',fits)
    save('all_135_prediction_protection_counts.csv',safety); save('all_prediction_protection_flagged_dates.csv',pd.concat(protection_dates,ignore_index=True) if protection_dates else pd.DataFrame(columns=[*KEYS,'date',*FLAGS]))
    save('posthoc_fast_rise_and_fall_diagnostics_per_seed.csv',fast_rows); save('fixed_threshold75_false_alarm_and_observed_fall_diagnostics_per_seed.csv',false_rows)
    save('fixed_threshold75_all_false_alarm_dates.csv',pd.concat(false_dates,ignore_index=True) if false_dates else pd.DataFrame(columns=[*KEYS,'date','observed_pm25','predicted_pm25']))
    checks.update({f'maximum_{k}_difference':v for k,v in maxima.items()})
    checks.update(prediction_files_recomputed=135,concentration_bins_recomputed=675,phase_rows_recomputed=810,
        base_pollution_gate_fraction_original_predictions_exact=True,frozen_phase_probability_and_nonrise_magnitude_exact=True,
        prior_original_and_phase_outer_predictions_exact=True,selected_aliases_exact=True,real_only_aliases_exact=True,
        threshold_metadata_recomputed=7,training_mass_redistribution_bundles_recomputed=25,
        no_upper_prediction_clamp=True,no_model_fit_or_model_loading_in_report=True,posthoc_phase_and_fast_masks_never_model_inputs=True)
    return rows,bins,phases,frames,frozen,checks,safety,fast_rows,false_rows,threshold_table,mass_table,peaks


def contrasts(rows):
    for baseline in ('original_hgb','phase_mse'):
        paired=[]
        for (fold,seed,arm),g in rows.groupby(['fold','seed','arm'],sort=False):
            g=g.set_index('objective')
            for obj in OBJECTIVES:
                if obj==baseline:continue
                row=dict(fold=fold,seed=seed,arm=arm,objective=obj)
                for field in METRICS:
                    row[field+'_difference']=float(g.loc[obj,field]-g.loc[baseline,field])
                    if field.startswith('rmse'):row[field+'_change_pct']=float(100*(g.loc[obj,field]/g.loc[baseline,field]-1))
                paired.append(row)
        paired=pd.DataFrame(paired); stem='new_vs_same_arm_'+baseline
        save(stem+'_per_seed.csv',paired); save(stem+'_mean_sd.csv',summarize(paired,[c for c in paired if c not in KEYS]))
    increments=[]
    for (fold,seed,obj),g in rows.groupby(['fold','seed','objective'],sort=False):
        g=g.set_index('arm')
        for reference in ('real_only','bootstrap'):
            row=dict(fold=fold,seed=seed,objective=obj,reference=reference)
            for field in METRICS:row[field+'_difference']=float(g.loc['parent_epoch100',field]-g.loc[reference,field])
            increments.append(row)
    increments=pd.DataFrame(increments); save('GAN_vs_matched_real_and_bootstrap_per_seed.csv',increments)
    save('GAN_vs_matched_real_and_bootstrap_mean_sd.csv',summarize(increments,[c for c in increments if c not in ('fold','seed','objective','reference')],('fold','objective','reference')))


def figure_metrics(summary,phases,frozen):
    fig,axes=plt.subplots(4,3,figsize=(180*MM,185*MM),sharex=True,sharey='row')
    fig.subplots_adjust(left=.105,right=.985,top=.875,bottom=.065,wspace=.17,hspace=.20)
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
                ax.errorbar(np.arange(3)+(k-2)*.095,mean,yerr=sd,color=COLORS[k],marker=MARKERS[k],linestyle='none',
                    markerfacecolor='white',markersize=2.7,markeredgewidth=.6,elinewidth=.55,capsize=1.1,capthick=.5)
            if i==0:ax.set_title(FOLD_LABELS[fold]+'\n选定：'+LABELS[frozen['decisions'][fold]['selected_candidate']],fontsize=7,pad=5)
            if j==0:ax.set_ylabel(label,labelpad=3)
            ax.text(.025,.98,chr(97+i*3+j)+'.',transform=ax.transAxes,va='top',fontsize=7)
            ax.set_xticks(np.arange(3),['真实','重采样','GAN']); ax.set_xlim(-.36,2.36); drawing.open_axes(ax)
        axes[i,0].set_ylim(0,maximum*1.16)
    handles=[Line2D([],[],color=c,marker=m,markerfacecolor='white',linestyle='none',markersize=3,label=LABELS[o]) for o,c,m in zip(OBJECTIVES,COLORS,MARKERS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.99),ncol=3,columnspacing=1.3,handletextpad=.45,fontsize=7)
    return fig


def figure_scatter(frames):
    fig,axes=plt.subplots(2,2,figsize=(165*MM,165*MM),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.98,top=.94,bottom=.11,wspace=.20,hspace=.22)
    values=np.concatenate([frames['main',42,'parent_epoch100',obj][['observed_pm25','predicted_pm25']].to_numpy().ravel() for obj in FIXED])
    upper=max(250,int(np.ceil(values.max()/50)*50)); exported=[]
    for i,obj in enumerate(FIXED):
        ax=axes.ravel()[i]; f=frames['main',42,'parent_epoch100',obj]; y,p=f.observed_pm25.to_numpy(),f.predicted_pm25.to_numpy(); high=y>75; e=p[high]-y[high]
        ax.scatter(y[~high],p[~high],s=5,color='.68',alpha=.65,linewidths=0)
        ax.scatter(y[high],p[high],s=15,facecolors='none',edgecolors='black',linewidths=.5)
        ax.plot([0,upper],[0,upper],color='black',ls='--',lw=.6); ax.set(xlim=(0,upper),ylim=(0,upper)); ax.set_aspect('equal',adjustable='box')
        ax.set_xticks(np.arange(0,upper+1,50)); ax.set_yticks(np.arange(0,upper+1,50)); ax.set_title(LABELS[obj],fontsize=7,pad=4)
        if i>=2:ax.set_xlabel('观测PM₂.₅/('+UNIT+')',labelpad=3)
        if i%2==0:ax.set_ylabel('估计PM₂.₅/('+UNIT+')',labelpad=3)
        ax.text(.035,.97,chr(97+i)+'.',transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.17,.96,f'>75 RMSE={np.sqrt(np.mean(e**2)):.2f}\n偏差={e.mean():.2f}',transform=ax.transAxes,va='top',fontsize=7,linespacing=1.15)
        drawing.open_axes(ax); exported.append(f.assign(objective=obj,arm='parent_epoch100',fixed_seed=42))
    handles=[Line2D([],[],marker='o',color='.68',linestyle='none',markersize=3,label='观测≤75'),Line2D([],[],marker='o',color='black',markerfacecolor='white',linestyle='none',markersize=3,label='观测>75'),Line2D([],[],color='black',ls='--',lw=.6,label='1∶1线')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.015),ncol=3,fontsize=7)
    save('main_GAN_seed42_all_four_scatter_predictions.csv',pd.concat(exported,ignore_index=True))
    return fig


def figure_peak(frames):
    fig,ax=plt.subplots(figsize=(180*MM,85*MM)); fig.subplots_adjust(left=.10,right=.985,top=.80,bottom=.22)
    f=frames['main',42,'parent_epoch100','original_hgb']; peak=pd.Timestamp(f.date.iloc[int(f.observed_pm25.argmax())])
    mask=pd.to_datetime(f.date).between(peak-pd.Timedelta(days=5),peak+pd.Timedelta(days=5)); window=f.loc[mask,['date','observed_pm25']].reset_index(drop=True); dates=pd.to_datetime(window.date)
    assert window.date.tolist()==pd.date_range('2023-01-05','2023-01-15').strftime('%Y-%m-%d').tolist()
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
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.28),ncol=3,frameon=False,fontsize=7); drawing.open_axes(ax)
    save('peak_process_all_four_methods_all_seeds.csv',pd.concat(raw,ignore_index=True)); save('peak_process_three_seed_mean_range.csv',pd.concat(summaries,ignore_index=True))
    return fig


def table(frame,fields,rename=None):return frame.loc[:,fields].rename(columns=rename or {}).round(3).to_markdown(index=False)


def write_reports(summary,phase_summary,fast_summary,false_summary,frozen,safety,thresholds,masses,peaks):
    work=summary.copy(); work['验证期']=work.fold.map(FOLD_LABELS); work['数据']=work.arm.map(ARM_LABELS); work['方法']=work.objective.map(LABELS); work['低估比例/%']=100*work.below_fraction_high_mean
    fields=['验证期','数据','方法','rmse_high_mean','rmse_clean_mean','bias_high_mean','低估比例/%','peak_prediction_mean']
    names=dict(rmse_high_mean='>75 RMSE',rmse_clean_mean='≤75 RMSE',bias_high_mean='>75偏差',peak_prediction_mean='真实最高日预测')
    parent=table(work.loc[work.arm.eq('parent_epoch100')],fields,names)
    choices='；'.join(FOLD_LABELS[f]+'：'+LABELS[frozen['decisions'][f]['selected_candidate']] for f in FOLDS)
    main=summary.loc[summary.fold.eq('main')&summary.arm.eq('parent_epoch100')].set_index('objective')
    sentence='物化约束GAN臂主验证期，四个固定方法的高值RMSE分别为'+ '、'.join(f"{LABELS[o]} {main.loc[o,'rmse_high_mean']:.2f}" for o in FIXED)+' μg/m³。真实最高日观测231.2，对应预测均值分别为'+ '、'.join(f"{main.loc[o,'peak_prediction_mean']:.2f}" for o in FIXED)+'。'
    brief=f'''# 上升幅度专家对照

2026-10-15。完成50次新回归拟合（训练内8次、外层42次）。原相位分类器、非升专家、base、污染gate、路由和物化约束GAN全部冻结；没有新增分类器、GAN或独立污染事件。保存135组外层预测、675个浓度分段和810个事后阶段指标。

{sentence}

{parent}

训练内选定：{choices}。旧相位模型作为既有0拟合候选保留，选择仅依据两个更早年度；没有根据外层结果重新选模型。原正式模型未替换。结果属于反复查看验证期上的探索性比较，旧测试期未重新评分。
'''
    guards=[]
    for fold in FOLDS:
        for c in frozen['decisions'][fold]['comparisons']:guards.append(dict(验证期=FOLD_LABELS[fold],候选=LABELS[c['candidate']],通过=c['eligible'],平均高值比例=c['mean_high_ratio'],平均绝对偏差比例=c['mean_abs_bias_ratio'],评分=c['score']))
    phase=phase_summary.loc[phase_summary.arm.eq('parent_epoch100')&phase_summary.band.eq('high')&phase_summary.objective.isin(FIXED)].copy()
    phase['验证期']=phase.fold.map(FOLD_LABELS); phase['方法']=phase.objective.map(LABELS); phase['阶段']=phase.phase.map(dict(rise='上升',fall='下降',unchanged='持平'))
    fast=fast_summary.loc[fast_summary.arm.eq('parent_epoch100')&fast_summary.objective.isin(FIXED)&fast_summary.category.isin(['fast_rise','high_fast_rise'])].copy()
    fast['验证期']=fast.fold.map(FOLD_LABELS); fast['方法']=fast.objective.map(LABELS); fast['分组']=fast.category.map(dict(fast_rise='全部快速上升',high_fast_rise='高值快速上升'))
    false=false_summary.loc[false_summary.arm.eq('parent_epoch100')&false_summary.objective.isin(FIXED)].copy(); false['验证期']=false.fold.map(FOLD_LABELS); false['方法']=false.objective.map(LABELS)
    protection=safety.groupby('objective',sort=False)[list(FLAGS)].sum().reset_index(); save('protection_counts_sum_over_display_configurations.csv',protection)
    peak=peaks.loc[peaks.arm.eq('parent_epoch100')&peaks.objective.isin(CANDIDATES)].copy()
    peakmean=summarize(peak,['maximum_observation','prediction_at_maximum_observation','actual_peak_phase_probability','actual_peak_rise_magnitude','actual_peak_upper_endpoint_p1'])
    save('actual_highest_day_fixed_phase_endpoints_three_seed_mean_sd.csv',peakmean)
    peakmean['验证期']=peakmean.fold.map(FOLD_LABELS); peakmean['方法']=peakmean.objective.map(LABELS)
    complete=brief+f'''
## 方法与边界

只替换原相位模型的上升幅度专家。升幅q75在真实及同一批合成正Δ行上，用原权重拟合正增量条件75%分位数。快速上升重权仍用平方损失：当前真实训练前缀内正Δ的自然频率90%分位数为阈值，采用NumPy linear插值、Δ≥阈值；仅真实快速上升行原权重乘4，再将所有真实上升行共同缩放，保持它们原来的绝对总权重。合成行始终每行0.25，没有放大合成高值。阈值不使用合成或验证数据。

原真实行先按浓度>75加权8倍、在全体原真实行内归一至总权重Nreal；专家不另做分支均值归一。阈值共7次元数据计算，不是额外模型拟合。4个内层训练前缀及21个外层唯一训练组合各拟合两名新上升专家，共50次；真实臂同折三显示种子共用一个实际seed42模型。内层2019年两条既有路由共用专家。

推理保持tail=lag1+p×max(0,up)−(1−p)×clip(down,0,lag1)，最终为base+fraction×(tail−base)。p、down、base、原污染gate和fraction逐行冻结。只用原history26，环境为同日输入、历史观测截至t−1，任务为同日浓度估计；当前真实PM、phase、fast标签均不作为推理输入。

两新方法有意将上升幅度估计向上尾或加权成本倾斜。最终混合浓度不是75%分位数；固定p与被修改的幅度专家不再对应同一个条件均值分布，不能宣称均值无偏或自然校准概率。HGB的L2参数保持1，但本机sklearn 1.7.2对pinball损失的叶值更新使用加权残差分位数并忽略该步骤L2，参数相同不等于跨损失有效正则化完全等效。

这是统计幅度修正，不是新增物化机理或守恒方程。原GAN的域/定义、DI/RI方向、峰值约束及精确AP配额不变；使用同批历史端点，没有新增独立污染事件。原q75全浓度水平试验、全体delta控制与本轮只改正Δ专家并不等价。

## 训练内筛选

原相位作为已有0拟合候选，与两名新专家一起按相同规则筛选。任一年高值RMSE比例≤1.05、两年均值≤0.98，整体≤1.05、普通日≤1.10，平均绝对高值偏差比例≤0.95。原绝对偏差<1时要求绝对偏差不恶化并从相对均值中排除。通过者按0.6高值比例+0.3绝对偏差比例+0.1整体比例排序，字典序打破平局，否则回退原HGB。报告在读取外层指标前独立复算20条内层结果及选择；旧相位预测精确复现，没有根据外层结果删除该候选。

{pd.DataFrame(guards).round(4).to_markdown(index=False)}

## 全部数据臂

{table(work,fields,names)}

## 阈值及真实上升权重质量守恒

{table(thresholds,['key','train_end','threshold','n_real','n_positive','n_fast'])}

25个实际训练组合的真实上升/快速上升权重重配、缩放系数及合成质量逐项保存。真实上升总权重与合成权重保持，快速上升质量增大来自其他真实上升行的重新分配，不构成新增数据。相同外层前缀的阈值跨三数据臂和种子共用。

{table(masses,['stage','key','n_real_rise','n_real_fast','real_rise_rescale','real_rise_mass_before','real_rise_mass_after','real_fast_mass_before','real_fast_mass_after','synthetic_mass_before','synthetic_mass_after'])}

## 高值上升、下降与持平（事后分组）

阶段由观测PM_t−观测PM_(t−1)定义，上升>0、下降<0、持平=0。含当前目标，仅用于验证后的误差诊断，不能据此选择推理专家。

{table(phase,['验证期','方法','阶段','n_mean','rmse_mean','bias_mean'],dict(n_mean='日数',rmse_mean='RMSE',bias_mean='偏差'))}

## 快速上升与假警报（固定诊断规则）

快速上升组用每折训练q90判定观测Δ，不根据验证期重新定阈值；它仍含当前观测、不能作为已知推理阶段。普通正增量、快速上升、高值快速上升和真实下降的完整逐seed/均值SD表均保留。

{table(fast,['验证期','方法','分组','training_q90_mean','n_mean','rmse_mean','bias_mean'],dict(training_q90_mean='训练q90',n_mean='日数',rmse_mean='RMSE',bias_mean='偏差'))}

假警报固定为预测>75且观测≤75，假警报率的分母为观测≤75日数；错误发现比例的分母为全部预测>75日数。下表同时保存真实下降日误差，防止只抬高上升预测而增加假峰。所有数值和日期仅用于诊断，不用于调阈值、权重或外层重选。

{table(false,['验证期','方法','false_positive_mean','false_alarm_rate_mean','false_discovery_fraction_mean','false_positive_on_observed_fall_mean','fall_rmse_mean','fall_bias_mean'],dict(false_positive_mean='假警报日数均值',false_alarm_rate_mean='假警报率',false_discovery_fraction_mean='错误发现比例',false_positive_on_observed_fall_mean='下降日假警报数',fall_rmse_mean='全部下降日RMSE',fall_bias_mean='全部下降日偏差'))}

## 真实最高日与固定上端点（事后诊断）

保持幅度专家、base和fraction固定，令p=1得到base+fraction×(lag1+up−base)，是该行相位混合的上端点。它不是真实可用模型表现，也不作为候选或筛选分数；下表仅说明新上升幅度是否改变固定端点。实际预测仍使用冻结的原p。全部135配置的最大预测日期与真实最高日期另表列出，两个日期没有混用。

{table(peakmean,['验证期','方法','maximum_observation_mean','prediction_at_maximum_observation_mean','actual_peak_phase_probability_mean','actual_peak_rise_magnitude_mean','actual_peak_upper_endpoint_p1_mean'],dict(maximum_observation_mean='观测最高值',prediction_at_maximum_observation_mean='该日模型预测',actual_peak_phase_probability_mean='冻结p',actual_peak_rise_magnitude_mean='升幅预测',actual_peak_upper_endpoint_p1_mean='固定p=1上端点'))}

## 数值保护与完整性

{protection.to_markdown(index=False)}

以上为135显示配置的保护次数总和，包含选定映射及真实臂重复槽，不能当独立日期或模型拟合次数。下降幅度clip到lag1保证非负浓度，并未给PM浓度设置预测上限；所有触发日期另存CSV。

new_vs_same_arm_original_hgb和new_vs_same_arm_phase_mse分别比较同数据臂相对原HGB与旧相位的改变量；GAN_vs_matched_real_and_bootstrap比较相同方法中GAN相对真实/重采样的增量，逐seed及均值±样本SD均保留。负ΔRMSE表示误差变小，不能据此断言显著性或把结构收益当作GAN收益。SD是三个来源槽的离散程度；真实臂实际只有一个模型，均不是置信区间。

135份预测、675浓度段、810阶段指标由报告从CSV复算；冻结概率、非升幅度、base、gate、fraction、原预测及选定/真实臂映射精确核对。>150日期三个折仅3、2、7日，结果不稳定；1∶1两侧比例接近50%不能代替RMSE或保证峰值准确。当前验证期已反复查看，不能作为新盲测。报告0拟合、0模型加载、不改数据或科学方案，原正式模型未替换。
'''
    (REPORT/'简短汇报.md').write_text(brief,encoding='utf-8'); (REPORT/'完整结果.md').write_text(complete,encoding='utf-8')
    (REPORT/'图注.md').write_text(f'''图1 三验证期全部三数据臂的上升幅度对照。四行分别为高值（>75）、普通日（≤75）、高值真实上升日、高值真实下降日RMSE；全部四固定方法及训练内选定映射保留。点和误差棒为三显示来源均值±样本SD。{choices}。真实臂共用一个实际seed42模型，重复槽不构成独立重复；升降组含当前观测，仅用于事后诊断。

图2 主验证期物化约束GAN臂固定seed42的四方法共同轴散点，使用全部549日；灰点为观测≤75、空心点为观测>75，虚线1∶1。各面板坐标等比例，共同上限覆盖全部观测与预测。指标为33个高值日的RMSE和偏差，没有选择更好的种子。训练内选定属于既有分支映射，不重复画。

图3 主验证期GAN臂真实最高日2023-01-10前后各5日过程（01-05至01-15）。黑线为观测，其他线为三来源预测均值，淡色范围为三来源最小—最大，不是置信区间。竖线为真实最高日。窗口按事后观测确定，只作个案诊断；纵轴覆盖全部窗口预测与观测。

单位μg/m³；全部图为探索性验证结果。两新专家属于统计上尾倾斜，最终混合浓度不是q75或新增物理守恒。原相位分类器、非升专家、原污染gate、base、路由及GAN物化规则不变。
''',encoding='utf-8')


def main():
    if not (OUT/'experiment_complete.json').exists():raise RuntimeError('Wait for completed experiment; partial results are not reported.')
    if (REPORT/'report_integrity_audit.json').exists():raise FileExistsError('Refusing to overwrite a frozen report')
    FIGURES.mkdir(parents=True,exist_ok=True)
    rows,bins,phases,frames,frozen,checks,safety,fast_rows,false_rows,thresholds,masses,peaks=completed_data()
    summary=summarize(rows); save('all_45_groups_three_seed_mean_sd.csv',summary)
    phase_summary=summarize(phases,['n','rmse','bias','mae'],('fold','arm','objective','phase','band')); save('all_270_phase_groups_three_seed_mean_sd.csv',phase_summary)
    fast_fields=['training_q90','n','rmse','bias','mae','rise_magnitude_MAE']; fast_summary=summarize(fast_rows,fast_fields,('fold','arm','objective','category'))
    save('posthoc_fast_rise_and_fall_three_seed_mean_sd.csv',fast_summary)
    false_fields=[c for c in false_rows if c not in KEYS]; false_summary=summarize(false_rows,false_fields)
    save('fixed_threshold75_false_alarm_and_observed_fall_three_seed_mean_sd.csv',false_summary)
    contrasts(rows); write_reports(summary,phase_summary,fast_summary,false_summary,frozen,safety,thresholds,masses,peaks)
    drawing.style(); figures=[('Fig01_三验证期上升幅度与数据臂完整对照',figure_metrics(summary,phase_summary,frozen)),
        ('Fig02_主验证期GAN固定种子四方法共同轴散点',figure_scatter(frames)),('Fig03_最高浓度过程时序',figure_peak(frames))]
    dimensions=[]
    for name,fig in figures:
        for ext in ('png','svg'):fig.savefig(FIGURES/(name+'.'+ext),dpi=600)
        dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM)); plt.close(fig)
    tracked(__file__); tracked(drawing.__file__)
    assert all(sha(path)==digest for path,digest in HASHES.items())
    audit=dict(status='passed',checks=checks,experiment_actual_new_regressor_fits=50,experiment_actual_new_phase_classifier_fits=0,
        experiment_actual_new_nonrise_fits=0,experiment_actual_new_base_fits=0,experiment_actual_new_GAN_fits=0,experiment_actual_new_pollution_gate_fits=0,
        threshold_metadata_computations=7,report_actual_new_fits=0,report_model_loads=0,source_sha256=HASHES,source_files_unchanged=True,
        output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name not in ('report_integrity_audit.json','agent_visual_review.json')},
        figures=dimensions,font_size_pt=7,raster_dpi=600,pdf_written=False,no_outer_selection=True,no_incumbent_replacement=True,
        independent_real_only_model_per_fold_method=1,visual_review_required=True)
    (REPORT/'report_integrity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status='passed',prediction_files=135,bins=675,phases=810,figures=3,report_fits=0,checks=checks),ensure_ascii=False))


if __name__=='__main__':main()
