"""Report the completed process-only phase-classifier ablation; zero fits.

Only saved CSV/JSON artifacts are read. No model is loaded or fitted. All
observed phase and fast-rise masks are posthoc diagnostic groups.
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
OUT=ROOT/'outputs/process_phase_20261015'
PRIOR=ROOT/'outputs/rise_amplitude_20261015'
REPORT=OUT/'report'
FIGURES=REPORT/'figures'
FOLDS=('main','historical_2020','historical_2021')
SEEDS=(42,2026,3407)
ARMS=('real_only','bootstrap','parent_epoch100')
EXISTING=('original_hgb','phase_mse','rise_q75','rise_fast4')
NEW=('q75_process_phase','old_phase_guarded','process_guarded')
FIXED=(*EXISTING,*NEW)
CANDIDATES=FIXED[1:]
OBJECTIVES=(*FIXED,'training_selected')
PLOT_SUBSET=('original_hgb','rise_q75','q75_process_phase','process_guarded')
KEYS=('fold','seed','arm','objective')
GROUPS=('fold','arm','objective')
LABELS=dict(original_hgb='原HGB',phase_mse='原相位',rise_q75='升幅q75',
    rise_fast4='快速上升重权',q75_process_phase='过程判相q75',
    old_phase_guarded='原判相收缩',process_guarded='过程判相收缩',training_selected='训练内选定')
ARM_LABELS=dict(real_only='真实数据',bootstrap='配额重采样',parent_epoch100='物化约束GAN')
FOLD_LABELS=drawing.FOLD_LABELS
ARM_COLORS=('#555555','#0072B2','#D55E00')
ARM_MARKERS=('o','s','^')
SUBSET_COLORS=('#555555','#0072B2','#D55E00','#009E73')
SUBSET_MARKERS=('o','s','^','D')
FLAGS=('tail_floor_applied','rise_floor_applied','nonrise_floor_applied','nonrise_upper_applied','phase_tail_floor_applied')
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


def summarize(frame,fields=METRICS,groups=GROUPS):
    rows=[]
    for key,g in frame.groupby(list(groups),sort=False,dropna=False):
        row=dict(zip(groups,key)); row.update(display_seed_slots=len(g),independent_models=1 if row.get('arm')=='real_only' else len(g))
        for field in fields:row[field+'_mean']=float(g[field].mean()); row[field+'_sd']=float(g[field].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def verify_formula(f,mode,original=None,q75=None):
    lag=f.observed_lag1.to_numpy(float); tail=f.tail_prediction.to_numpy(float); raw=f.raw_tail_prediction.to_numpy(float)
    if mode=='original_hgb':
        np.testing.assert_array_equal(f.tail_floor_applied,np.zeros(len(f),bool))
        return max(check(tail,raw),check(f.predicted_pm25,f.original_prediction))
    p=f.rise_probability.to_numpy(float); up=f.raw_rise_magnitude.to_numpy(float); down=f.raw_nonrise_magnitude.to_numpy(float)
    assert ((p>=0)&(p<=1)).all()
    safe=lag+p*np.maximum(0,up)-(1-p)*np.clip(down,0,lag)
    rawphase=lag+p*up-(1-p)*down
    error=max(check(f.rise_magnitude,np.maximum(0,up)),check(f.nonrise_magnitude,np.clip(down,0,lag)))
    for name,truth in [('rise_floor_applied',up<0),('nonrise_floor_applied',down<0),('nonrise_upper_applied',down>lag),('phase_class_prediction',p>=.5)]:
        np.testing.assert_array_equal(f[name].to_numpy(bool),truth)
    if mode in EXISTING:
        error=max(error,check(raw,rawphase),check(tail,np.maximum(0,safe)),check(f.predicted_pm25,f.base_prediction+f.mixing_fraction*(tail-f.base_prediction)))
        np.testing.assert_array_equal(f.tail_floor_applied.to_numpy(bool),safe<0)
    else:
        assert original is not None and q75 is not None
        oldp=q75.rise_probability.to_numpy(float); oldtail=original.tail_prediction.to_numpy(float)
        guarded=mode in ('old_phase_guarded','process_guarded'); weight=p if guarded else np.ones(len(f))
        q=f.base_prediction.to_numpy(float)+f.mixing_fraction.to_numpy(float)*(np.maximum(0,safe)-f.base_prediction.to_numpy(float))
        prediction=f.original_prediction.to_numpy(float)+weight*(q-f.original_prediction.to_numpy(float)) if guarded else q
        etail=oldtail+weight*(np.maximum(0,safe)-oldtail) if guarded else np.maximum(0,safe)
        eraw=oldtail+weight*(rawphase-oldtail) if guarded else rawphase
        error=max(error,check(f.reference_rise_probability,oldp),check(f.reference_q75_prediction,q75.predicted_pm25),
            check(f.original_tail_prediction,oldtail),check(f.phase_tail_prediction,np.maximum(0,safe)),check(f.raw_phase_tail_prediction,rawphase),
            check(f.phase_q75_prediction,q),check(f.correction_weight,weight),check(f.correction_before_shrink,q-f.original_prediction.to_numpy(float)),
            check(f.correction_after_shrink,prediction-f.original_prediction.to_numpy(float)),check(f.predicted_pm25,prediction),
            check(tail,etail),check(raw,eraw),check(f.phase_predicted_increment,np.maximum(0,safe)-lag))
        np.testing.assert_array_equal(f.tail_floor_applied,np.zeros(len(f),bool))
        np.testing.assert_array_equal(f.phase_tail_floor_applied.to_numpy(bool),safe<0)
        if mode=='old_phase_guarded':np.testing.assert_array_equal(p,oldp)
        if guarded:
            assert (prediction>=np.minimum(f.original_prediction.to_numpy(float),q)-1e-10).all()
            assert (prediction<=np.maximum(f.original_prediction.to_numpy(float),q)+1e-10).all()
    error=max(error,check(f.predicted_tail_increment,tail-lag))
    assert np.isfinite(f.predicted_pm25).all() and (f.predicted_pm25>=0).all()
    return error


def classifier_metrics(y,lag,p):
    truth=(y>lag).astype(int); pred=p>=.5; eps=np.finfo(p.dtype).eps; prob=np.clip(p,eps,1-eps)
    rank=pd.Series(p).rank(method='average').to_numpy(float); npos=int(truth.sum()); nneg=len(truth)-npos
    result=dict(n=len(y),n_rise=npos,brier_natural=float(np.mean((p-truth)**2)),
        logloss_natural=float(-np.mean(truth*np.log(prob)+(1-truth)*np.log(1-prob))),
        auc_natural=float((rank[truth==1].sum()-npos*(npos+1)/2)/(npos*nneg)),accuracy_threshold_0p5=float((pred==truth).mean()),
        true_positive=int((pred&(truth==1)).sum()),false_positive=int((pred&(truth==0)).sum()),
        true_negative=int((~pred&(truth==0)).sum()),false_negative=int((~pred&(truth==1)).sum()))
    for name,mask in [('all_rise',truth==1),('all_nonrise',truth==0),('high_rise',(y>75)&(truth==1)),('high_nonrise',(y>75)&(truth==0))]:
        result['n_'+name]=int(mask.sum());result['mean_probability_'+name]=float(p[mask].mean()) if mask.any() else np.nan
    return result


def audit_inner(frozen):
    table=read_csv(OUT/'inner_metrics.csv'); prior=read_csv(PRIOR/'inner_metrics.csv'); diagnostics0=read_csv(OUT/'inner_classifier_diagnostics.csv')
    assert len(table)==35 and len(diagnostics0)==10
    maximum=formula=diagdiff=0.; diagnostics=[]
    for (year,sid),g in table.groupby(['year','spec_id'],sort=False):
        frames={r.candidate:read_csv(r.predictions_path) for r in g.itertuples()}
        for row in g.itertuples():
            f=frames[row.candidate];formula=max(formula,verify_formula(f,row.candidate,frames['original_hgb'],frames['rise_q75']))
            for name,value in metrics(f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float)).items():
                if name in table:maximum=max(maximum,check(value,getattr(row,name)))
            if row.candidate in EXISTING:
                matched=prior.loc[prior.year.eq(year)&prior.spec_id.eq(sid)&prior.candidate.eq(row.candidate)];assert len(matched)==1
                pd.testing.assert_frame_equal(f,read_csv(matched.iloc[0].predictions_path),check_exact=True)
        for variant,mode in [('history26','rise_q75'),('process38','q75_process_phase')]:
            f=frames[mode]; values=classifier_metrics(f.observed_pm25.to_numpy(float),f.observed_lag1.to_numpy(float),f.rise_probability.to_numpy(float))
            ref=diagnostics0.loc[diagnostics0.year.eq(year)&diagnostics0.spec_id.eq(sid)&diagnostics0.classifier_variant.eq(variant)];assert len(ref)==1
            for name,value in values.items():diagdiff=max(diagdiff,check(value,ref.iloc[0][name]))
            diagnostics.append(dict(year=year,spec_id=sid,classifier_variant=variant,**values))
    guards=[]
    for fold in FOLDS:
        decision=frozen['decisions'][fold];eligible=[]
        assert set(c['candidate'] for c in decision['comparisons'])==set(CANDIDATES)
        for c in decision['comparisons']:
            outcomes=[]
            for year in decision['inner_years']:
                g=table.loc[table.year.eq(year)&table.spec_id.eq(decision['spec']['id'])].set_index('candidate');old,new=g.loc['original_hgb'],g.loc[c['candidate']]
                ob,nb=abs(old.bias_high),abs(new.bias_high)
                item=dict(year=year,high_ratio=float(new.rmse_high/old.rmse_high),overall_ratio=float(new.rmse_all/old.rmse_all),
                    clean_ratio=float(new.rmse_clean/old.rmse_clean),abs_bias_ratio=float(nb/ob) if ob>=1 else None,near_zero_bias_nonworse=bool(nb<=ob) if ob<1 else True)
                outcomes.append(item);guards.append(dict(fold=fold,candidate=c['candidate'],selected=decision['selected_candidate'],**item))
            mh=float(np.mean([r['high_ratio'] for r in outcomes]));ma=float(np.mean([r['overall_ratio'] for r in outcomes]));bb=[r['abs_bias_ratio'] for r in outcomes if r['abs_bias_ratio'] is not None];mb=float(np.mean(bb)) if bb else 1.
            passed=bool(max(r['high_ratio'] for r in outcomes)<=1.05 and mh<=.98 and max(r['overall_ratio'] for r in outcomes)<=1.05 and max(r['clean_ratio'] for r in outcomes)<=1.10 and (mb<=.95 if bb else True) and all(r['near_zero_bias_nonworse'] for r in outcomes))
            score=.6*mh+.3*mb+.1*ma
            assert passed==c['eligible'];check([mh,ma,mb,score],[c['mean_high_ratio'],c['mean_overall_ratio'],c['mean_abs_bias_ratio'],c['score']])
            if passed:eligible.append((score,c['candidate']))
        assert (min(eligible)[1] if eligible else 'original_hgb')==decision['selected_candidate'] and decision['fallback']==(not eligible)
    save('inner_metrics_all_35_rows.csv',table);save('chronological_inner_guards_all_candidates_all_years.csv',pd.DataFrame(guards));save('all_10_inner_classifier_diagnostics_recomputed.csv',pd.DataFrame(diagnostics))
    return dict(inner_metric_maximum_difference=maximum,inner_formula_maximum_difference=formula,inner_classifier_metric_maximum_difference=diagdiff,
        inherited_four_inner_methods_exact=True,inner_selection_independently_recomputed_before_outer_metrics=True)


def audit_training_and_thresholds(fits):
    values=read_json(PRIOR/'training_thresholds.json');assert len(values)==7
    threshold_map={};thresholds=[]
    for r in values:
        folder=OUT/'inner'/r['key'].replace('inner_','') if r['key'].startswith('inner_') else OUT/('fold_'+r['key'].removeprefix('outer_'))
        real=read_csv(folder/'real_training_inputs.csv');delta=real.PM25.to_numpy(float)-real.PM25_lag1.to_numpy(float);positive=delta[delta>0]
        q=float(np.quantile(positive,.90,method='linear'));check(q,r['threshold'])
        assert len(real)==r['n_real'] and len(positive)==r['n_positive'] and int((delta>=q).sum())==r['n_fast']
        assert real.context_date.le(r['train_end']).all() and r['only_real_eligible_training_endpoints']
        thresholds.append({k:v for k,v in r.items() if not k.endswith('sha256')})
        if r['key'].startswith('outer_'):threshold_map[r['key'].removeprefix('outer_')]=q
    audits=[]
    for fit in fits.itertuples():
        folder=Path(fit.folder);audit=read_json(folder/'training_audit.json');assert audit['stage']==fit.stage
        real_folder=folder.parent if audit['stage']=='inner' else folder.parents[2]
        real=read_csv(real_folder/'real_training_inputs.csv');extra=None if not audit['n_generated'] else read_csv(folder.parent/'generated_training.csv')
        frame=real if extra is None else pd.concat([real,extra],ignore_index=True)
        x=frame[audit['feature_names']].to_numpy(float); y=frame.PM25.to_numpy(float);phase=(y>frame.PM25_lag1.to_numpy(float)).astype(int)
        w=np.where(real.PM25.to_numpy(float)>75,8.,1.);w=w/w.mean();weights=np.r_[w,np.full(len(frame)-len(real),.25)]
        assert x.shape[1]==38 and len(real)==audit['n_real'] and len(frame)-len(real)==audit['n_generated']
        assert int(phase.sum())==audit['n_rise'] and int((phase==0).sum())==audit['n_nonrise']
        check([weights[:len(real)].sum(),weights[len(real):].sum()],[audit['real_weight_sum'],audit['generated_weight_sum']])
        assert frame.context_date.le(audit['train_end']).all()
        audits.append(dict(stage=fit.stage,key=fit.key,fit_seed=fit.fit_seed,train_end=audit['train_end'],n_real=len(real),n_generated=len(frame)-len(real),
            n_rise=int(phase.sum()),n_nonrise=int((phase==0).sum()),real_weight_sum=float(w.sum()),generated_weight_sum=float(weights[len(real):].sum()),
            classifier_input_columns=38,frozen_expert_input_columns=26,actual_new_classifier_fits=1))
    assert len(audits)==25
    save('all_7_inherited_real_training_q90_threshold_metadata.csv',pd.DataFrame(thresholds));save('all_25_actual_phase_classifier_training_bundles.csv',pd.DataFrame(audits))
    return threshold_map,pd.DataFrame(thresholds),pd.DataFrame(audits)


def completed_data():
    done=read_json(OUT/'experiment_complete.json');protocol=read_json(OUT/'protocol_before_fitting.json');frozen=read_json(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_phase_classifier_fits']==25 and done['new_inner_classifier_fits']==4 and done['new_outer_classifier_fits']==21
    assert all(done[name]==0 for name in ('actual_new_regressor_fits','new_base_fits','new_pollution_gate_fits','new_GAN_fits'))
    assert done['no_test_scoring'] and done['no_incumbent_replacement'] and done['only_training_inner_selection']
    assert frozen['no_outer_data_used'] and protocol['existing_validation_is_exploratory']
    assert frozen['inner_metrics_sha256']==sha(OUT/'inner_metrics.csv') and frozen['protocol_sha256']==sha(OUT/'protocol_before_fitting.json')
    fits=read_csv(OUT/'fit_counts.csv');assert len(fits)==25 and fits.actual_new_classifier_fits.sum()==25 and fits.stage.eq('inner').sum()==4 and fits.stage.eq('outer').sum()==21
    checks=audit_inner(frozen)
    threshold_map,thresholds,audits=audit_training_and_thresholds(fits)
    rows0=read_csv(OUT/'validation_metrics.csv');bins0=read_csv(OUT/'concentration_bin_metrics.csv');phases0=read_csv(OUT/'phase_metrics.csv');class0=read_csv(OUT/'classifier_diagnostics.csv')
    assert len(rows0)==216 and len(bins0)==1080 and len(phases0)==1296 and len(class0)==54 and not rows0.duplicated(list(KEYS)).any()
    frames={};rows=[];bins=[];phases=[];peaks=[];safety=[];protection_dates=[];fast_rows=[];false_rows=[];false_dates=[];class_rows=[];probability_rows=[]
    maxima=dict(metric=0.,formula=0.,bin=0.,phase=0.,classifier=0.)
    ampnames=['raw_rise_magnitude','rise_magnitude','raw_nonrise_magnitude','nonrise_magnitude','rise_floor_applied','nonrise_floor_applied','nonrise_upper_applied']
    for fold in FOLDS:
        choice=frozen['decisions'][fold]['selected_candidate'];context=read_csv(OUT/f'fold_{fold}'/'validation_inputs.csv')
        for seed in SEEDS:
            for arm in ARMS:
                for obj in OBJECTIVES:
                    key=(fold,seed,arm,obj);ref=rows0.loc[rows0.fold.eq(fold)&rows0.seed.eq(seed)&rows0.arm.eq(arm)&rows0.objective.eq(obj)];assert len(ref)==1
                    row=ref.iloc[0];assert row.selected_candidate==choice;f=read_csv(row.predictions_path);frames[key]=f;mode=choice if obj=='training_selected' else obj
                    assert len(f)==(549 if fold=='main' else 365) and f.date.is_unique and f.date.tolist()==context.context_date.tolist()
                    check(f.observed_pm25,context.PM25);check(f.observed_lag1,context.PM25_lag1)
                    original=frames[fold,seed,arm,'original_hgb'];q75=frames.get((fold,seed,arm,'rise_q75'))
                    maxima['formula']=max(maxima['formula'],verify_formula(f,mode,original,q75))
                    same=['base_prediction','gate_probability','mixing_fraction','original_prediction']
                    pd.testing.assert_frame_equal(f[same],original[same],check_exact=True)
                    if mode in NEW:pd.testing.assert_frame_equal(f[ampnames],q75[ampnames],check_exact=True)
                    if mode=='process_guarded':
                        plain=frames[fold,seed,arm,'q75_process_phase']
                        pd.testing.assert_series_equal(f.rise_probability,plain.rise_probability,check_exact=True)
                        check(f.phase_q75_prediction,plain.predicted_pm25)
                    if obj in EXISTING:pd.testing.assert_frame_equal(f,read_csv(PRIOR/f'fold_{fold}'/f'seed_{seed}'/arm/obj/'predictions.csv'),check_exact=True)
                    if obj=='training_selected':pd.testing.assert_frame_equal(f,frames[fold,seed,arm,choice],check_exact=True)
                    if arm=='real_only' and seed!=42:pd.testing.assert_frame_equal(f,frames[fold,42,arm,obj],check_exact=True)
                    y,p=f.observed_pm25.to_numpy(float),f.predicted_pm25.to_numpy(float);values=metrics(y,p)
                    for name,value in values.items():maxima['metric']=max(maxima['metric'],check(value,row[name]))
                    rows.append(dict(zip(KEYS,key),selected_candidate=choice,n_real=int(row.n_real),n_generated=int(row.n_generated),**values))
                    imax,ipeak=int(np.argmax(p)),int(np.argmax(y));peak=dict(zip(KEYS,key),maximum_prediction_date=f.date.iloc[imax],maximum_prediction=float(p[imax]),
                        observed_at_maximum_prediction=float(y[imax]),error_at_maximum_prediction=float(p[imax]-y[imax]),maximum_observation_date=f.date.iloc[ipeak],maximum_observation=float(y[ipeak]),
                        prediction_at_maximum_observation=float(p[ipeak]),error_at_maximum_observation=float(p[ipeak]-y[ipeak]),same_maximum_date=imax==ipeak)
                    assert row.peak_date==f.date.iloc[ipeak] and row.maximum_prediction_date==f.date.iloc[imax]
                    check(row.observed_at_maximum_prediction,y[imax])
                    if mode!='original_hgb':
                        end0=f.base_prediction+f.mixing_fraction*(f.observed_lag1-f.nonrise_magnitude-f.base_prediction)
                        end1=f.base_prediction+f.mixing_fraction*(f.observed_lag1+f.rise_magnitude-f.base_prediction)
                        effective0=np.minimum(end0,f.original_prediction) if mode in ('old_phase_guarded','process_guarded') else end0
                        effective1=np.maximum(end1,f.original_prediction) if mode in ('old_phase_guarded','process_guarded') else end1
                        assert (p>=effective0.to_numpy(float)-1e-10).all() and (p<=effective1.to_numpy(float)+1e-10).all()
                        peak.update(actual_peak_phase_probability=float(f.rise_probability.iloc[ipeak]),actual_peak_rise_magnitude=float(f.rise_magnitude.iloc[ipeak]),
                            actual_peak_nonrise_magnitude=float(f.nonrise_magnitude.iloc[ipeak]),actual_peak_phase_lower_endpoint_p0=float(end0.iloc[ipeak]),actual_peak_phase_upper_endpoint_p1=float(end1.iloc[ipeak]),
                            actual_peak_original_hgb=float(f.original_prediction.iloc[ipeak]),actual_peak_conservative_model_upper_bound=float(effective1.iloc[ipeak]),
                            actual_peak_correction_weight=float(f.correction_weight.iloc[ipeak]) if 'correction_weight' in f else 1.)
                    peaks.append(peak)
                    flags={name:f[name].to_numpy(bool) if name in f else np.zeros(len(f),bool) for name in FLAGS}
                    safety.append(dict(zip(KEYS,key),**{name:int(mask.sum()) for name,mask in flags.items()},raw_tail_min=float(f.raw_tail_prediction.min()),tail_min=float(f.tail_prediction.min()),maximum_prediction=float(p.max())))
                    flagged=np.logical_or.reduce(list(flags.values()))
                    if flagged.any():protection_dates.append(f.loc[flagged].assign(fold=fold,seed=seed,arm=arm,objective=obj))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi);e=p[mask]-y[mask];v=dict(bin_index=index,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,bias=float(e.mean()) if len(e) else np.nan)
                        b=bins0.loc[bins0.fold.eq(fold)&bins0.seed.eq(seed)&bins0.arm.eq(arm)&bins0.objective.eq(obj)&bins0.bin_index.eq(index)];assert len(b)==1
                        for name in ('n','rmse','bias'):maxima['bin']=max(maxima['bin'],check(v[name],b.iloc[0][name]))
                        bins.append(dict(zip(KEYS,key),**v))
                    change=y-f.observed_lag1.to_numpy(float)
                    for phase,pmask in [('rise',change>0),('fall',change<0),('unchanged',change==0)]:
                        for band,bmask in [('all',np.ones(len(y),bool)),('high',y>75)]:
                            mask=pmask&bmask;e=p[mask]-y[mask];v=dict(phase=phase,band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,bias=float(e.mean()) if len(e) else np.nan,mae=float(abs(e).mean()) if len(e) else np.nan)
                            b=phases0.loc[phases0.fold.eq(fold)&phases0.seed.eq(seed)&phases0.arm.eq(arm)&phases0.objective.eq(obj)&phases0.phase.eq(phase)&phases0.band.eq(band)];assert len(b)==1
                            for name in ('n','rmse','bias','mae'):maxima['phase']=max(maxima['phase'],check(v[name],b.iloc[0][name]))
                            phases.append(dict(zip(KEYS,key),**v))
                    q=threshold_map[fold]
                    for category,mask in [('fast_rise',change>=q),('high_fast_rise',(change>=q)&(y>75)),('positive_nonfast_rise',(change>0)&(change<q)),('fall',change<0),('high_fall',(change<0)&(y>75))]:
                        e=p[mask]-y[mask];fast_rows.append(dict(zip(KEYS,key),category=category,training_q90=q,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,bias=float(e.mean()) if len(e) else np.nan,mae=float(abs(e).mean()) if len(e) else np.nan))
                    alarm=p>75;high=y>75;fp=alarm&~high;tp=alarm&high;fall=change<0
                    false_rows.append(dict(zip(KEYS,key),n=len(y),n_observed_high=int(high.sum()),n_predicted_high=int(alarm.sum()),true_positive=int(tp.sum()),false_positive=int(fp.sum()),false_negative=int((~alarm&high).sum()),true_negative=int((~alarm&~high).sum()),
                        false_alarm_rate=float(fp.sum()/(~high).sum()),false_discovery_fraction=float(fp.sum()/alarm.sum()) if alarm.any() else 0.,false_positive_on_observed_fall=int((fp&fall).sum()),fall_n=int(fall.sum()),fall_rmse=float(np.sqrt(np.mean((p[fall]-y[fall])**2))),fall_bias=float((p[fall]-y[fall]).mean())))
                    if fp.any():false_dates.append(f.loc[fp].assign(fold=fold,seed=seed,arm=arm,objective=obj,observed_delta=change[fp],observed_fall=fall[fp],false_alarm_threshold=75.))
                for variant,mode in [('history26','rise_q75'),('process38','q75_process_phase')]:
                    f=frames[fold,seed,arm,mode];p=f.rise_probability.to_numpy(float);values=classifier_metrics(f.observed_pm25.to_numpy(float),f.observed_lag1.to_numpy(float),p)
                    ref=class0.loc[class0.fold.eq(fold)&class0.seed.eq(seed)&class0.arm.eq(arm)&class0.classifier_variant.eq(variant)];assert len(ref)==1
                    for name,value in values.items():maxima['classifier']=max(maxima['classifier'],check(value,ref.iloc[0][name]))
                    class_rows.append(dict(fold=fold,seed=seed,arm=arm,classifier_variant=variant,**values))
                    probability_rows.append(pd.DataFrame(dict(fold=fold,seed=seed,arm=arm,classifier_variant=variant,date=f.date,observed_pm25=f.observed_pm25,observed_lag1=f.observed_lag1,observed_rise=f.observed_pm25>f.observed_lag1,rise_probability=p,predicted_rise=p>=.5)))
    rows,bins,phases,peaks,safety,fast_rows,false_rows,class_rows=map(pd.DataFrame,(rows,bins,phases,peaks,safety,fast_rows,false_rows,class_rows))
    save('all_216_prediction_configurations_per_seed.csv',rows);save('all_1080_concentration_bins_per_seed.csv',bins);save('all_1296_posthoc_phase_rows_per_seed.csv',phases)
    save('all_216_maximum_prediction_day_vs_maximum_observation_day.csv',peaks);save('actual_new_phase_classifier_fit_counts_25.csv',fits)
    save('all_216_prediction_protection_counts.csv',safety);save('all_prediction_protection_flagged_dates.csv',pd.concat(protection_dates,ignore_index=True) if protection_dates else pd.DataFrame(columns=[*KEYS,'date',*FLAGS]))
    save('posthoc_fast_rise_and_fall_diagnostics_per_seed.csv',fast_rows);save('fixed_threshold75_false_alarm_and_observed_fall_diagnostics_per_seed.csv',false_rows)
    save('fixed_threshold75_all_false_alarm_dates.csv',pd.concat(false_dates,ignore_index=True) if false_dates else pd.DataFrame(columns=[*KEYS,'date','observed_pm25','predicted_pm25']))
    save('all_54_outer_classifier_diagnostics_recomputed.csv',class_rows);save('all_54_classifier_configurations_date_level_scores.csv',pd.concat(probability_rows,ignore_index=True))
    checks.update({f'maximum_{k}_difference':v for k,v in maxima.items()})
    checks.update(prediction_files_recomputed=216,concentration_bins_recomputed=1080,phase_rows_recomputed=1296,classifier_configurations_recomputed=54,
        base_pollution_gate_fraction_original_predictions_exact=True,frozen_q75_and_nonrise_magnitudes_exact=True,inherited_four_outer_methods_exact=True,
        selected_aliases_exact=True,real_only_aliases_exact=True,inherited_q90_metadata_recomputed=7,training_bundles_recomputed=25,
        per_seed_frozen_expert_bounds_verified=True,no_upper_prediction_clamp=True,no_model_fit_or_model_loading_in_report=True,posthoc_phase_and_fast_masks_never_model_inputs=True)
    return rows,bins,phases,frames,frozen,checks,safety,fast_rows,false_rows,thresholds,audits,peaks,class_rows


def contrasts(rows,class_rows):
    pairs=[('all_vs_original',o,'original_hgb') for o in OBJECTIVES if o!='original_hgb']
    pairs+=[('process_vs_old_q75','q75_process_phase','rise_q75'),('process_guard_vs_old_guard','process_guarded','old_phase_guarded'),
        ('old_guard_vs_old_plain','old_phase_guarded','rise_q75'),('process_guard_vs_process_plain','process_guarded','q75_process_phase')]
    changes=[]
    for (fold,seed,arm),g in rows.groupby(['fold','seed','arm'],sort=False):
        g=g.set_index('objective')
        for comparison,obj,baseline in pairs:
            row=dict(fold=fold,seed=seed,arm=arm,comparison=comparison,objective=obj,baseline=baseline)
            for field in METRICS:
                row[field+'_difference']=float(g.loc[obj,field]-g.loc[baseline,field])
                if field.startswith('rmse'):row[field+'_change_pct']=float(100*(g.loc[obj,field]/g.loc[baseline,field]-1))
            changes.append(row)
    changes=pd.DataFrame(changes);save('all_matched_method_contrasts_per_seed.csv',changes)
    fields=[c for c in changes if c not in ('fold','seed','arm','comparison','objective','baseline')]
    save('all_matched_method_contrasts_mean_sd.csv',summarize(changes,fields,('fold','arm','comparison','objective','baseline')))
    increments=[]
    for (fold,seed,obj),g in rows.groupby(['fold','seed','objective'],sort=False):
        g=g.set_index('arm')
        for ref in ('real_only','bootstrap'):
            row=dict(fold=fold,seed=seed,objective=obj,reference=ref)
            for field in METRICS:row[field+'_difference']=float(g.loc['parent_epoch100',field]-g.loc[ref,field])
            increments.append(row)
    increments=pd.DataFrame(increments);save('GAN_vs_matched_real_and_bootstrap_per_seed.csv',increments)
    save('GAN_vs_matched_real_and_bootstrap_mean_sd.csv',summarize(increments,[c for c in increments if c not in ('fold','seed','objective','reference')],('fold','objective','reference')))
    clas=[]
    for (fold,seed,arm),g in class_rows.groupby(['fold','seed','arm'],sort=False):
        g=g.set_index('classifier_variant');row=dict(fold=fold,seed=seed,arm=arm)
        for field in ('brier_natural','logloss_natural','auc_natural','accuracy_threshold_0p5','mean_probability_high_rise','mean_probability_high_nonrise'):
            row[field+'_process_minus_history']=float(g.loc['process38',field]-g.loc['history26',field])
        clas.append(row)
    clas=pd.DataFrame(clas);save('process38_minus_history26_classifier_per_seed.csv',clas)
    save('process38_minus_history26_classifier_mean_sd.csv',summarize(clas,[c for c in clas if c not in ('fold','seed','arm')],('fold','arm')))


def delta_metric_rows(rows,phases):
    records=[]
    for (fold,seed,arm),g in rows.groupby(['fold','seed','arm'],sort=False):
        g=g.set_index('objective')
        for obj in FIXED:
            for metric in ('rmse_high','rmse_clean'):
                records.append(dict(fold=fold,seed=seed,arm=arm,objective=obj,metric=metric,change_pct=float(100*(g.loc[obj,metric]/g.loc['original_hgb',metric]-1))))
            for phase in ('rise','fall'):
                z=phases.loc[phases.fold.eq(fold)&phases.seed.eq(seed)&phases.arm.eq(arm)&phases.phase.eq(phase)&phases.band.eq('high')].set_index('objective')
                records.append(dict(fold=fold,seed=seed,arm=arm,objective=obj,metric='high_'+phase,change_pct=float(100*(z.loc[obj,'rmse']/z.loc['original_hgb','rmse']-1))))
    records=pd.DataFrame(records);summary=summarize(records,['change_pct'],('fold','arm','objective','metric'))
    save('figure01_RMSE_change_pct_per_seed.csv',records);save('figure01_RMSE_change_pct_mean_sd.csv',summary)
    return summary


def figure_metrics(changes,frozen):
    fig,axes=plt.subplots(4,3,figsize=(190*MM,230*MM),sharey=True)
    fig.subplots_adjust(left=.20,right=.985,top=.91,bottom=.065,wspace=.16,hspace=.38)
    metric_names=('rmse_high','rmse_clean','high_rise','high_fall')
    titles=('高值（>75）','普通日（≤75）','高值上升日','高值下降日')
    for i,metric in enumerate(metric_names):
        selected=changes.loc[changes.metric.eq(metric)]
        low=float((selected.change_pct_mean-selected.change_pct_sd).min());high=float((selected.change_pct_mean+selected.change_pct_sd).max())
        span=max(2.,high-low);lo=min(-.5,low)-span*.12;hi=max(.5,high)+span*.12
        for j,fold in enumerate(FOLDS):
            ax=axes[i,j];ax.axvline(0,color='.6',lw=.55,ls='--',zorder=1)
            for k,arm in enumerate(ARMS):
                z=changes.loc[changes.fold.eq(fold)&changes.metric.eq(metric)&changes.arm.eq(arm)].set_index('objective').loc[list(FIXED)]
                ax.errorbar(z.change_pct_mean,np.arange(len(FIXED))+(k-1)*.20,xerr=z.change_pct_sd,
                    color=ARM_COLORS[k],marker=ARM_MARKERS[k],linestyle='none',markerfacecolor='white',markersize=2.7,markeredgewidth=.55,elinewidth=.55,capsize=1,capthick=.45,zorder=3)
            ax.set_xlim(lo,hi);ax.set_ylim(len(FIXED)-.55,-.55);ax.set_yticks(np.arange(len(FIXED)),[LABELS[o] for o in FIXED]);ax.tick_params(axis='y',length=0,pad=4)
            ax.text(.02,1.035,chr(97+i*3+j)+'. '+titles[i],transform=ax.transAxes,fontsize=7,va='bottom')
            if i==0:ax.set_title(FOLD_LABELS[fold]+'\n选定：'+LABELS[frozen['decisions'][fold]['selected_candidate']],fontsize=7,pad=22)
            if i==3:ax.set_xlabel('相对原HGB的ΔRMSE/%',labelpad=4)
            drawing.open_axes(ax);ax.tick_params(axis='y',length=0)
            if j>0:ax.tick_params(axis='y',labelleft=False)
    handles=[Line2D([],[],color=c,marker=m,markerfacecolor='white',linestyle='none',markersize=3,label=ARM_LABELS[a]) for a,c,m in zip(ARMS,ARM_COLORS,ARM_MARKERS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.60,.995),ncol=3,columnspacing=1.8,handletextpad=.45,fontsize=7)
    return fig


def figure_scatter(frames):
    fig,axes=plt.subplots(2,2,figsize=(165*MM,165*MM),sharex=True,sharey=True)
    fig.subplots_adjust(left=.105,right=.98,top=.94,bottom=.11,wspace=.20,hspace=.22)
    values=np.concatenate([frames['main',42,'parent_epoch100',o][['observed_pm25','predicted_pm25']].to_numpy().ravel() for o in PLOT_SUBSET])
    upper=max(250,int(np.ceil(values.max()/50)*50));exported=[]
    for i,obj in enumerate(PLOT_SUBSET):
        ax=axes.ravel()[i];f=frames['main',42,'parent_epoch100',obj];y,p=f.observed_pm25.to_numpy(),f.predicted_pm25.to_numpy();high=y>75;e=p[high]-y[high]
        ax.scatter(y[~high],p[~high],s=5,color='.68',alpha=.65,linewidths=0);ax.scatter(y[high],p[high],s=15,facecolors='none',edgecolors='black',linewidths=.5)
        ax.plot([0,upper],[0,upper],color='black',ls='--',lw=.6);ax.set(xlim=(0,upper),ylim=(0,upper));ax.set_aspect('equal',adjustable='box')
        ax.set_xticks(np.arange(0,upper+1,50));ax.set_yticks(np.arange(0,upper+1,50));ax.set_title(LABELS[obj],fontsize=7,pad=4)
        if i>=2:ax.set_xlabel('观测PM₂.₅/('+UNIT+')',labelpad=3)
        if i%2==0:ax.set_ylabel('估计PM₂.₅/('+UNIT+')',labelpad=3)
        ax.text(.035,.97,chr(97+i)+'.',transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.17,.96,f'>75 RMSE={np.sqrt(np.mean(e**2)):.2f}\n偏差={e.mean():.2f}',transform=ax.transAxes,va='top',fontsize=7,linespacing=1.15)
        drawing.open_axes(ax);exported.append(f.assign(objective=obj,arm='parent_epoch100',fixed_seed=42))
    handles=[Line2D([],[],marker='o',color='.68',linestyle='none',markersize=3,label='观测≤75'),Line2D([],[],marker='o',color='black',markerfacecolor='white',linestyle='none',markersize=3,label='观测>75'),Line2D([],[],color='black',ls='--',lw=.6,label='1∶1线')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.015),ncol=3,fontsize=7)
    save('main_GAN_seed42_fixed_four_method_subset_scatter_predictions.csv',pd.concat(exported,ignore_index=True));return fig


def figure_peak(frames):
    fig,ax=plt.subplots(figsize=(180*MM,85*MM));fig.subplots_adjust(left=.10,right=.985,top=.80,bottom=.22)
    f=frames['main',42,'parent_epoch100','original_hgb'];peak=pd.Timestamp(f.date.iloc[int(f.observed_pm25.argmax())]);mask=pd.to_datetime(f.date).between(peak-pd.Timedelta(days=5),peak+pd.Timedelta(days=5))
    window=f.loc[mask,['date','observed_pm25']].reset_index(drop=True);dates=pd.to_datetime(window.date)
    assert window.date.tolist()==pd.date_range('2023-01-05','2023-01-15').strftime('%Y-%m-%d').tolist()
    ax.plot(dates,window.observed_pm25,color='black',lw=1,marker='o',markersize=3,label='观测');raw=[];summaries=[];maximum=float(window.observed_pm25.max())
    for i,obj in enumerate(PLOT_SUBSET):
        predictions=[]
        for seed in SEEDS:
            z=frames['main',seed,'parent_epoch100',obj].loc[mask].copy();pd.testing.assert_frame_equal(z[['date','observed_pm25']].reset_index(drop=True),window,check_exact=True)
            predictions.append(z.predicted_pm25.to_numpy(float));raw.append(z.assign(fold='main',seed=seed,arm='parent_epoch100',objective=obj))
        p=np.stack(predictions);mean=p.mean(axis=0);low=p.min(axis=0);high=p.max(axis=0);maximum=max(maximum,float(high.max()))
        ax.fill_between(dates,low,high,color=SUBSET_COLORS[i],alpha=.13,linewidth=0)
        ax.plot(dates,mean,color=SUBSET_COLORS[i],lw=.9,marker=SUBSET_MARKERS[i],markersize=3,markerfacecolor='white',label=LABELS[obj])
        summaries.append(window.assign(objective=obj,prediction_three_seed_mean=mean,prediction_seed_min=low,prediction_seed_max=high))
    ax.axvline(peak,color='.55',ls='--',lw=.6);ticks=dates.iloc[::2];ax.set_xticks(ticks,[d.strftime('%m-%d') for d in ticks]);upper=int(np.ceil(maximum/50)*50)
    ax.set_ylim(0,upper*1.03);ax.set_yticks(np.arange(0,upper+1,50));ax.set_xlabel('日期（2023年）',labelpad=4);ax.set_ylabel('PM₂.₅/('+UNIT+')',labelpad=4)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.28),ncol=3,frameon=False,fontsize=7);drawing.open_axes(ax)
    save('peak_process_fixed_four_method_subset_all_seeds.csv',pd.concat(raw,ignore_index=True));save('peak_process_fixed_four_method_subset_mean_range.csv',pd.concat(summaries,ignore_index=True));return fig


def table(frame,fields,rename=None):return frame.loc[:,fields].rename(columns=rename or {}).round(3).to_markdown(index=False)


def write_reports(summary,phase_summary,fast_summary,false_summary,class_summary,frozen,safety,thresholds,audits,peaks):
    work=summary.copy();work['验证期']=work.fold.map(FOLD_LABELS);work['数据']=work.arm.map(ARM_LABELS);work['方法']=work.objective.map(LABELS);work['低估比例/%']=100*work.below_fraction_high_mean
    fields=['验证期','数据','方法','rmse_high_mean','rmse_clean_mean','bias_high_mean','低估比例/%','peak_prediction_mean'];names=dict(rmse_high_mean='>75 RMSE',rmse_clean_mean='≤75 RMSE',bias_high_mean='>75偏差',peak_prediction_mean='真实最高日预测')
    choices='；'.join(FOLD_LABELS[f]+'：'+LABELS[frozen['decisions'][f]['selected_candidate']] for f in FOLDS)
    small=work.loc[work.arm.eq('parent_epoch100')&work.objective.isin(['original_hgb','rise_q75',*NEW,'training_selected'])]
    main=summary.loc[summary.fold.eq('main')&summary.arm.eq('parent_epoch100')].set_index('objective')
    sentence='主验证期GAN臂，高值RMSE：'+ '、'.join(f"{LABELS[o]} {main.loc[o,'rmse_high_mean']:.2f}" for o in ('original_hgb','rise_q75',*NEW))+' μg/m³。真实最高日观测231.2，相同顺序的预测均值为'+ '、'.join(f"{main.loc[o,'peak_prediction_mean']:.2f}" for o in ('original_hgb','rise_q75',*NEW))+'。'
    costs=[]
    for fold in FOLDS:
        g=summary.loc[summary.fold.eq(fold)&summary.arm.eq('parent_epoch100')].set_index('objective')
        for obj in ('rise_q75',*NEW):
            ph=phase_summary.loc[phase_summary.fold.eq(fold)&phase_summary.arm.eq('parent_epoch100')&phase_summary.phase.eq('fall')&phase_summary.band.eq('high')].set_index('objective')
            alarm=false_summary.loc[false_summary.fold.eq(fold)&false_summary.arm.eq('parent_epoch100')].set_index('objective')
            costs.append(dict(验证期=FOLD_LABELS[fold],方法=LABELS[obj],普通日RMSE变化百分比=100*(g.loc[obj,'rmse_clean_mean']/g.loc['original_hgb','rmse_clean_mean']-1),
                高值下降日RMSE=ph.loc[obj,'rmse_mean'],原HGB高值下降日RMSE=ph.loc['original_hgb','rmse_mean'],假警报日数均值=alarm.loc[obj,'false_positive_mean'],原HGB假警报日数均值=alarm.loc['original_hgb','false_positive_mean']))
    costs=pd.DataFrame(costs);save('GAN_clean_fall_and_false_alarm_tradeoffs_all_new_methods.csv',costs)
    brief=f'''# 过程信息判相对照

2026-10-15。完成25次新阶段分类器拟合（训练内4次、外层21次），0次新回归、GAN、base或污染gate拟合。原上升/非升幅度专家及物化约束冻结；只有新阶段分类器使用38列过程输入。

{sentence}

{table(small,fields,names)}

普通日和下降日代价同时保留：

{costs.round(3).to_markdown(index=False)}

训练内选定：{choices}。候选只按两个更早年度筛选，外层不重选。原正式模型未替换；这是反复查看验证期上的探索性比较，旧测试期未重新评分。
'''
    guards=[]
    for fold in FOLDS:
        for c in frozen['decisions'][fold]['comparisons']:guards.append(dict(验证期=FOLD_LABELS[fold],候选=LABELS[c['candidate']],通过=c['eligible'],平均高值比例=c['mean_high_ratio'],平均绝对偏差比例=c['mean_abs_bias_ratio'],评分=c['score']))
    phase=phase_summary.loc[phase_summary.arm.eq('parent_epoch100')&phase_summary.band.eq('high')&phase_summary.objective.isin(FIXED)].copy()
    phase['验证期']=phase.fold.map(FOLD_LABELS);phase['方法']=phase.objective.map(LABELS);phase['阶段']=phase.phase.map(dict(rise='上升',fall='下降',unchanged='持平'))
    fast=fast_summary.loc[fast_summary.arm.eq('parent_epoch100')&fast_summary.objective.isin(FIXED)&fast_summary.category.isin(['fast_rise','high_fast_rise'])].copy()
    fast['验证期']=fast.fold.map(FOLD_LABELS);fast['方法']=fast.objective.map(LABELS);fast['分组']=fast.category.map(dict(fast_rise='全部快速上升',high_fast_rise='高值快速上升'))
    false=false_summary.loc[false_summary.arm.eq('parent_epoch100')&false_summary.objective.isin(FIXED)].copy();false['验证期']=false.fold.map(FOLD_LABELS);false['方法']=false.objective.map(LABELS)
    classifier=class_summary.loc[class_summary.arm.eq('parent_epoch100')].copy();classifier['验证期']=classifier.fold.map(FOLD_LABELS);classifier['分类器']=classifier.classifier_variant.map(dict(history26='原26列',process38='过程38列'))
    protection=safety.groupby('objective',sort=False)[list(FLAGS)].sum().reset_index();save('protection_counts_sum_over_display_configurations.csv',protection)
    nonoriginal=peaks.loc[peaks.objective.ne('original_hgb')].copy();peakfields=[c for c in nonoriginal if c.startswith('actual_peak_')]+['maximum_observation','prediction_at_maximum_observation']
    peakmean=summarize(nonoriginal,peakfields);save('actual_highest_day_frozen_expert_endpoints_three_seed_mean_sd.csv',peakmean)
    peakmean=peakmean.loc[peakmean.arm.eq('parent_epoch100')&peakmean.objective.isin(('phase_mse','rise_q75',*NEW))].copy();peakmean['验证期']=peakmean.fold.map(FOLD_LABELS);peakmean['方法']=peakmean.objective.map(LABELS)
    complete=brief+f'''
## 方法与配对关系

原HGB、原相位、升幅q75、快速上升重权四个固定方法逐行精确复现旧轮预测。新增过程判相q75只将旧26列阶段分数p26换为38列分数p38；升幅q75与非升专家仍输入原26列。原判相收缩为original+p26×(old_q75−original)，过程判相收缩为original+p38×(process_q75−original)。正负修正均保留，无新阈值、幂次或浓度上限。

阶段尾部保持lag1+p×max(0,up)−(1−p)×clip(down,0,lag1)，并经原base和污染fraction混合。新分类器额外12列为PM历史变化、DI及其变化、NO₂及其变化、RI变化、BLH/RH变化、前三日降水和年周期。完全复用既有process38特征定义；当前环境可为原合成端点，所有历史环境按真实context_id对齐，禁止对合成表移位。新分类器38列，原专家/base/污染gate严格26列，没有当前真实PM或真实升降标签进入推理。

25次分类器拟合使用既有7叶HGB分类参数，真实行flat8（>75加权8倍）后仅在原真实行内归一，总质量Nreal；合成每行0.25。4个训练内前缀、21个外层唯一训练组合；真实臂三个显示种子共用一个seed42模型。分类标签为PM_t>观测lag1，非升类包含相等。保存35条训练内指标、216份外层预测、1080浓度段、1296事后阶段指标、54条外层分类器诊断。

p是加权阶段分类分数，不是自然频率校准概率。q75幅度属于上尾统计倾斜，混合浓度不是75%分位数；再次乘p的收缩也不构成严格条件期望公式。收缩逐行位于原HGB与对应q75预测之间，但p随样本变化，分组RMSE不保证介于两模型的分组RMSE之间，不能预先宣称保护普通日。过程信息为统计表征，不是新增守恒方程；GAN域/定义、DI/RI方向、峰值约束、AP精确配额及样本端点全部不变，没有新增独立污染事件。

过程判相q75对升幅q75隔离分类器表示变化；过程判相收缩对原判相收缩隔离同一收缩结构中的表示变化；两种收缩分别对各自未收缩模型检验收缩收益。上述同数据臂配对均保存逐seed及均值±样本SD。GAN相对真实数据/配额重采样的同方法增量另外保存，不能把结构变化收益当成GAN收益。

## 训练内筛选

继承3个既有候选并新增3个候选，共6候选沿用旧筛选门槛。任一年高值RMSE比例≤1.05、两年均值≤0.98、整体≤1.05、普通日≤1.10、平均绝对高值偏差比例≤0.95。原绝对偏差<1时要求绝对偏差不恶化并排除相对均值。通过者按0.6高值比例+0.3绝对偏差比例+0.1整体比例排序，字典序破同分，否则回退原HGB。报告在读取外层指标前独立复算35条训练内指标及全部选择。扩大候选集仍属于探索，不构成新的独立验证。

{pd.DataFrame(guards).round(4).to_markdown(index=False)}

## 全部数据臂和全部固定方法

{table(work,fields,names)}

## 阶段分类器自然频率诊断

下表在真实验证日等权评估原26列和新38列分数；Brier、logloss越小越好，AUC越大越好，评价不等于已经完成概率校准。0.5仅为既有固定分类诊断阈值，不参与新路由选择；完整54条逐seed含混淆计数、全上升/非升和高值分组概率均保存。

{table(classifier,['验证期','分类器','brier_natural_mean','logloss_natural_mean','auc_natural_mean','accuracy_threshold_0p5_mean','mean_probability_high_rise_mean','mean_probability_high_nonrise_mean'],dict(brier_natural_mean='Brier',logloss_natural_mean='logloss',auc_natural_mean='AUC',accuracy_threshold_0p5_mean='准确率',mean_probability_high_rise_mean='高值上升均p',mean_probability_high_nonrise_mean='高值非升均p'))}

## 高值上升、下降与持平（事后分组）

分组依据观测PM_t−观测lag1：上升>0、下降<0、持平=0。包含当前目标，仅用于验证后诊断，不能用真实阶段决定推理分支。改善上升日同时恶化下降日的情况均保留。

{table(phase,['验证期','方法','阶段','n_mean','rmse_mean','bias_mean'],dict(n_mean='日数',rmse_mean='RMSE',bias_mean='偏差'))}

## 快速上升与假警报

快速上升阈值沿用旧轮真实训练前缀正Δ的自然频率q90（linear插值、观测Δ≥阈值），报告只复核元数据，没有重估阈值用于优化。这些分组仍含当前目标。阈值及全部25个新分类器训练组合信息另表保存。

{table(thresholds,['key','train_end','threshold','n_real','n_positive','n_fast'])}

{table(fast,['验证期','方法','分组','training_q90_mean','n_mean','rmse_mean','bias_mean'],dict(training_q90_mean='训练q90',n_mean='日数',rmse_mean='RMSE',bias_mean='偏差'))}

假警报固定为预测>75且观测≤75；假警报率以观测≤75日数为分母，错误发现比例以预测>75日数为分母。全部假警报日期和下降日误差保留，不据此调整阈值或外层重选。

{table(false,['验证期','方法','false_positive_mean','false_alarm_rate_mean','false_discovery_fraction_mean','false_positive_on_observed_fall_mean','fall_rmse_mean','fall_bias_mean'],dict(false_positive_mean='假警报日数均值',false_alarm_rate_mean='假警报率',false_discovery_fraction_mean='错误发现比例',false_positive_on_observed_fall_mean='下降日假警报数',fall_rmse_mean='全部下降日RMSE',fall_bias_mean='全部下降日偏差'))}

## 真实最高日、模型最高预测日与固定专家端点

每个seed分别在真实最高日保存原HGB预测、实际阶段分数、升/非升幅度、p=0与p=1端点及收缩的保守上界。固定专家下，未收缩模型位于两个阶段端点之间；收缩模型还与原HGB凸混合，故保守上界为max(原HGB,p=1端点)。这是逐行统计模型范围，不是物理浓度上限。即使阶段分类完美，也不能跨过固定幅度端点。

下表为三显示来源均值，各seed端点不同；p=1反事实只作诊断，不作为可用模型结果或筛选分数。全部216份模型最高预测日期与真实最高日期均另表保存，二者没有混用。

{table(peakmean,['验证期','方法','maximum_observation_mean','prediction_at_maximum_observation_mean','actual_peak_phase_probability_mean','actual_peak_rise_magnitude_mean','actual_peak_phase_upper_endpoint_p1_mean','actual_peak_conservative_model_upper_bound_mean'],dict(maximum_observation_mean='观测最高值',prediction_at_maximum_observation_mean='该日预测',actual_peak_phase_probability_mean='实际p',actual_peak_rise_magnitude_mean='升幅',actual_peak_phase_upper_endpoint_p1_mean='p=1端点',actual_peak_conservative_model_upper_bound_mean='保守上界'))}

## 数值保护与完整性

{protection.to_markdown(index=False)}

保护次数为216显示配置合计，包含训练内选定映射及真实臂重复槽，不能当独立日期或拟合次数。下降幅度clip到lag1保证浓度非负，没有新增预测浓度上限。所有保护日期保留。

全部216份预测、1080浓度段、1296阶段指标和54分类器诊断由报告仅依据CSV独立复算；旧四方法、base/污染gate/fraction/原预测、固定幅度、选定别名和真实臂重复槽均核对。报告0拟合、0模型加载，不改科学方案。SD为三个显示来源的样本离散程度，不是置信区间；真实臂只有一个实际模型。>150三个验证期仅3、2、7日，不能据此作稳定极值结论。任务仍为同日环境与截至t−1观测历史的浓度估计，不能写成无同日环境的次日预报。原正式模型未替换。
'''
    (REPORT/'简短汇报.md').write_text(brief,encoding='utf-8');(REPORT/'完整结果.md').write_text(complete,encoding='utf-8')
    (REPORT/'图注.md').write_text(f'''图1 三验证期、全部三数据臂和全部七固定方法的相对原HGB RMSE变化。四行分别为高值（>75）、普通日（≤75）、高值观测上升日、高值观测下降日，三列为验证期。横轴100×(候选RMSE/同臂同seed原HGB RMSE−1)，负值为误差减小，虚线为0；先逐seed配对，再取三显示来源均值±样本SD。各行面板使用共同横轴范围，覆盖全部误差棒。训练内选定在列标题注明，属既有方法别名，未重复绘制；完整216配置另表保留。真实臂共用一个实际seed42模型。选定：{choices}。

图2 主验证期物化约束GAN臂固定seed42的四方法子集共同轴散点（原HGB、升幅q75、过程判相q75、过程判相收缩），全部549日均绘制；灰点为观测≤75、空心为观测>75、虚线1∶1。等比例共同轴覆盖全部观测与预测，面板指标为33个高值日RMSE和偏差。原判相收缩、原相位及快速上升重权的完整匹配对照见图1和完整表，不以子集代替全部比较，没有挑选更优种子。

图3 主验证期GAN臂真实最高日2023-01-10前后各5日（01-05至01-15），方法子集与图2相同。黑线为观测，其他线为三显示来源预测均值，淡色范围为最小—最大，不是置信区间；虚线为真实最高日。窗口由事后观测确定，仅作个案诊断；纵轴覆盖全部窗口观测和预测。其余三个固定方法的完整结果和峰日端点见CSV。

所有浓度单位μg/m³。升降及快速上升组含当前真实观测，仅用于事后诊断。原幅度专家、base、污染gate和GAN物化约束冻结；新分类器的38列过程信息属于统计表征，加权阶段分数不是自然校准概率。结果为反复查看验证期上的探索性比较，不能作为新盲测结论。
''',encoding='utf-8')


def main():
    if not (OUT/'experiment_complete.json').exists():raise RuntimeError('Wait for completed experiment; partial results are not reported.')
    if (REPORT/'report_integrity_audit.json').exists():raise FileExistsError('Refusing to overwrite frozen report')
    FIGURES.mkdir(parents=True,exist_ok=True)
    rows,bins,phases,frames,frozen,checks,safety,fast_rows,false_rows,thresholds,audits,peaks,class_rows=completed_data()
    summary=summarize(rows);save('all_72_groups_three_seed_mean_sd.csv',summary)
    phase_summary=summarize(phases,['n','rmse','bias','mae'],('fold','arm','objective','phase','band'));save('all_432_phase_groups_three_seed_mean_sd.csv',phase_summary)
    fast_summary=summarize(fast_rows,['training_q90','n','rmse','bias','mae'],('fold','arm','objective','category'));save('posthoc_fast_rise_and_fall_three_seed_mean_sd.csv',fast_summary)
    false_summary=summarize(false_rows,[c for c in false_rows if c not in KEYS]);save('fixed_threshold75_false_alarm_and_observed_fall_three_seed_mean_sd.csv',false_summary)
    class_summary=summarize(class_rows,[c for c in class_rows if c not in ('fold','seed','arm','classifier_variant')],('fold','arm','classifier_variant'));save('all_18_classifier_groups_three_seed_mean_sd.csv',class_summary)
    contrasts(rows,class_rows);write_reports(summary,phase_summary,fast_summary,false_summary,class_summary,frozen,safety,thresholds,audits,peaks)
    changes=delta_metric_rows(rows,phases);drawing.style()
    figures=[('Fig01_三验证期全部方法和数据臂的相对RMSE变化',figure_metrics(changes,frozen)),('Fig02_主验证期GAN固定种子四方法子集共同轴散点',figure_scatter(frames)),('Fig03_最高浓度过程时序',figure_peak(frames))]
    dimensions=[]
    for name,fig in figures:
        for ext in ('png','svg'):fig.savefig(FIGURES/(name+'.'+ext),dpi=600)
        dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM));plt.close(fig)
    tracked(__file__);tracked(drawing.__file__)
    assert all(sha(path)==digest for path,digest in HASHES.items())
    audit=dict(status='passed',checks=checks,experiment_actual_new_phase_classifier_fits=25,experiment_actual_new_regressor_fits=0,
        experiment_actual_new_GAN_fits=0,experiment_actual_new_base_fits=0,experiment_actual_new_pollution_gate_fits=0,
        report_actual_new_fits=0,report_model_loads=0,inherited_threshold_metadata_recomputed=7,source_sha256=HASHES,source_files_unchanged=True,
        output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name not in ('report_integrity_audit.json','agent_visual_review.json')},
        figures=dimensions,font_size_pt=7,raster_dpi=600,pdf_written=False,no_outer_selection=True,no_incumbent_replacement=True,
        independent_real_only_model_per_fold_method=1,visual_review_required=True)
    (REPORT/'report_integrity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status='passed',prediction_files=216,bins=1080,phases=1296,classifiers=54,figures=3,report_fits=0,checks=checks),ensure_ascii=False))


if __name__=='__main__':main()
