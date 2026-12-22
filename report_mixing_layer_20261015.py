"""Read completed mixing-layer ablation only: no fitting, model loading or selection."""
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
OUT = ROOT/'outputs/mixing_layer_20261015'
REPORT, FIGURES = OUT/'report', OUT/'report/figures'
FOLDS = ('main','historical_2020','historical_2021')
SEEDS = (42,2026,3407)
ARMS = ('real_only','bootstrap','parent_epoch100')
FIXED = ('original_hgb','mixing_hgb','proxy_routed','proxy_unrouted')
OBJECTIVES = (*FIXED,'training_selected')
KEYS = ('fold','seed','arm','objective')
GROUPS = ('fold','arm','objective')
LABELS = dict(original_hgb='原HGB',mixing_hgb='稀释特征HGB',proxy_routed='代理量+原路由',proxy_unrouted='纯代理量',training_selected='训练内选定')
ARM_LABELS = dict(real_only='真实数据',bootstrap='配额重采样',parent_epoch100='物化约束GAN')
FOLD_LABELS = drawing.FOLD_LABELS
COLORS = ('#4B4B4B','#0072B2','#D55E00','#CC79A7','#009E73')
MARKERS = ('o','s','^','v','D')
UNIT, MM, HASHES = 'μg·m⁻³',1/25.4,{}
METRICS = tuple(f'{name}_{tag}' for tag in ('all','high','clean','gt115','gt150') for name in ('rmse','bias','below_fraction'))+('peak_prediction','maximum_prediction')
FLAGS = ('current_height_floor_applied','previous_height_floor_applied','raw_height_ratio_undefined','ratio_clip_low','ratio_clip_high','tail_floor_applied')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    path=Path(path); HASHES[str(path)]=sha(path)
    return pd.read_csv(path,float_precision='round_trip')


def read_json(path):
    path=Path(path); HASHES[str(path)]=sha(path)
    return json.loads(path.read_text(encoding='utf-8'))


def save(name,frame):
    frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,equal_nan=True)
    aa,bb=np.asarray(a,float),np.asarray(b,float)
    d=np.abs(aa-bb); return float(np.nanmax(d)) if d.size and np.isfinite(d).any() else 0.


def metrics(y,p):
    e=p-y; result={}
    for tag,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75),('gt115',y>115),('gt150',y>150)]:
        ee=e[mask]
        result['n_'+tag]=int(mask.sum())
        for name,value in [('rmse',np.sqrt(np.mean(ee**2))),('bias',ee.mean()),('below_fraction',(ee<0).mean())]:
            result[name+'_'+tag]=float(value)
        if tag!='all': result['mae_'+('pollution' if tag=='high' else tag)]=float(abs(ee).mean())
    observed,predicted=y>75,p>75
    tp=int((observed&predicted).sum()); fp=int((~observed&predicted).sum()); fn=int((observed&~predicted).sum())
    result.update(n=len(y),n_pollution=int(observed.sum()),rmse_pollution=result['rmse_high'],bias_pollution=result['bias_high'],
        mae=float(abs(e).mean()),r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
        pollution_precision=tp/(tp+fp) if tp+fp else 0.,pollution_recall=tp/(tp+fn) if tp+fn else 0.,
        pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,n_negative_prediction=int((p<0).sum()),
        largest_5_error_SSE_fraction=float(np.sort(e**2)[-5:].sum()/np.sum(e**2)),
        peak_observed=float(y.max()),peak_prediction=float(p[np.argmax(y)]),maximum_prediction=float(p.max()))
    return result


def formula(frame,bounds,past_pm):
    current,previous=frame.current_BLH_raw.to_numpy(float),frame.BLH_lag1.to_numpy(float)
    floor=bounds['height_floor']; safe=np.maximum(previous,floor)/np.maximum(current,floor)
    ratio=np.clip(safe,bounds['ratio_min'],bounds['ratio_max'])
    raw=np.divide(previous,current,out=np.full(len(frame),np.nan),where=current>0)
    expected=dict(current_height_floor_applied=current<floor,previous_height_floor_applied=previous<floor,
        raw_height_ratio=raw,raw_height_ratio_defined=current>0,safe_height_ratio=safe,mixing_ratio=ratio,
        ratio_clip_low=safe<bounds['ratio_min'],ratio_clip_high=safe>bounds['ratio_max'],
        log_H_ratio=-np.log(ratio),PM_dilution_proxy=past_pm*ratio)
    error=0.
    for name,value in expected.items(): error=max(error,check(frame[name].to_numpy(),value))
    assert np.isfinite(frame[['safe_height_ratio','mixing_ratio','log_H_ratio','PM_dilution_proxy']]).all().all()
    return error


def boundary_and_input_audit(data):
    records=read_json(OUT/'boundary_metadata_computations.json')
    assert len(records)==7 and len({r['cutoff'] for r in records})==5
    bounds_map={}
    for r in records:
        b=read_json(r['path']); prefix=data.loc[data.date.le(r['cutoff'])]
        assert prefix.date.is_monotonic_increasing and pd.to_datetime(prefix.date).diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
        h=prefix.BLH.to_numpy(float); assert (h>0).all() and np.isfinite(h).all()
        ratio=h[:-1]/h[1:]
        check([b['height_floor'],b['ratio_min'],b['ratio_max']],[h.min(),ratio.min(),ratio.max()])
        assert b['real_prefix_days']==len(prefix) and b['continuous_pair_count']==len(prefix)-1
        assert b['first_seven_context_days_included'] and b['only_real_prefix_used']
        bounds_map[r['key']]=b
    input_rows,dates=[],[]; max_error=0.; files=[]
    for year in (2018,2019,2020,2021):
        folder=OUT/'inner'/f'year_{year}'
        for name in ('real_training_inputs.csv','validation_inputs.csv'):
            files.append((folder/name,bounds_map[f'inner_year_{year}'],'inner',str(year),name))
    for fold in FOLDS:
        folder=OUT/f'fold_{fold}'
        for name in ('real_training_inputs.csv','validation_inputs.csv'):
            files.append((folder/name,bounds_map[f'outer_{fold}'],'outer',fold,name))
        for path in sorted(folder.glob('seed_*/*/generated_training.csv')):
            files.append((path,bounds_map[f'outer_{fold}'],'generated',fold,path.parent.name))
    assert len(files)==32
    for path,bounds,stage,fold,name in files:
        f=read_csv(path); ids=f.context_id.to_numpy(int)
        np.testing.assert_array_equal(f.BLH_lag1.to_numpy(),data.BLH.iloc[ids-1].to_numpy())
        # pandas serializes float32 columns with their shortest float32 spelling,
        # while the explicit diagnostics column is promoted to float64 first.
        expected_current=f.BLH.to_numpy().astype(np.float32).astype(float) if stage=='generated' and name=='parent_epoch100' else f.BLH.to_numpy(float)
        np.testing.assert_array_equal(f.current_BLH_raw.to_numpy(),expected_current)
        np.testing.assert_array_equal(f.PM25_lag1.to_numpy(),data.PM25.iloc[ids-1].to_numpy())
        max_error=max(max_error,formula(f,bounds,f.PM25_lag1.to_numpy(float)))
        flags=dict(current_height_floor_applied=f.current_height_floor_applied.to_numpy(bool),
            previous_height_floor_applied=f.previous_height_floor_applied.to_numpy(bool),
            raw_height_ratio_undefined=~f.raw_height_ratio_defined.to_numpy(bool),
            ratio_clip_low=f.ratio_clip_low.to_numpy(bool),ratio_clip_high=f.ratio_clip_high.to_numpy(bool))
        counts={k:int(v.sum()) for k,v in flags.items()}
        diagnostic=read_json(path.parent/'generated_input_diagnostics.json') if stage=='generated' else read_json(path.parent/'input_diagnostics.json')['real' if name=='real_training_inputs.csv' else 'validation']
        expected_summary=dict(n=len(f),current_floor_count=counts['current_height_floor_applied'],previous_floor_count=counts['previous_height_floor_applied'],raw_ratio_undefined_count=counts['raw_height_ratio_undefined'],ratio_clip_low_count=counts['ratio_clip_low'],ratio_clip_high_count=counts['ratio_clip_high'],proxy_min=float(f.PM_dilution_proxy.min()),proxy_max=float(f.PM_dilution_proxy.max()))
        assert diagnostic==expected_summary
        input_rows.append(dict(path=str(path),stage=stage,fold_or_year=fold,role=name,n=len(f),proxy_min=float(f.PM_dilution_proxy.min()),proxy_max=float(f.PM_dilution_proxy.max()),**counts))
        flagged=np.logical_or.reduce(list(flags.values()))
        if flagged.any(): dates.append(f.loc[flagged].assign(source_path=str(path),stage=stage,fold_or_year=fold,role=name))
    save('all_32_input_safety_diagnostics.csv',pd.DataFrame(input_rows))
    save('all_input_floor_clip_or_undefined_raw_ratio_rows.csv',pd.concat(dates,ignore_index=True) if dates else pd.DataFrame(columns=['source_path']))
    save('all_7_training_prefix_boundaries.csv',pd.DataFrame(records))
    return bounds_map,dict(boundary_computations_verified=7,unique_training_cutoffs=5,input_files_verified=32,input_formula_maximum_difference=max_error),pd.DataFrame(input_rows)


def completed_data():
    done=read_json(OUT/'experiment_complete.json'); protocol=read_json(OUT/'protocol_before_fitting.json')
    frozen=read_json(OUT/'inner_selection_frozen.json')
    assert done['completed'] and done['actual_new_regressor_fits']==25
    assert done['new_inner_tail_fits']==4 and done['new_outer_tail_fits']==21
    assert done['new_GAN_fits']==done['new_gate_fits']==0 and done['no_test_scoring'] and not done['old_incumbents_replaced']
    assert frozen['no_outer_data_used'] and frozen['only_mixing_hgb_selectable'] and protocol['no_outer_selection']
    rows0=read_csv(OUT/'validation_metrics.csv'); bins0=read_csv(OUT/'concentration_bin_metrics.csv'); phases0=read_csv(OUT/'phase_metrics.csv')
    inner=read_csv(OUT/'inner_metrics.csv'); fits=read_csv(OUT/'fit_counts.csv')
    assert len(rows0)==135 and len(bins0)==675 and len(phases0)==810 and len(inner)==20 and len(fits)==25
    assert fits.groupby('stage').actual_new_HGB_fits.sum().to_dict()==dict(inner=4,outer=21)
    assert not rows0.duplicated(list(KEYS)).any() and set(rows0.objective)==set(OBJECTIVES)
    data=read_csv(ROOT/'data/supplied_data.csv'); data=data.loc[data.date.le('2023-08-31')].copy()
    bounds_map,bound_checks,input_rows=boundary_and_input_audit(data)
    frames,observations,rows,bins,phases,peaks,safety,safety_dates,max_days={},{},[],[],[],[],[],[],[]
    metric_error=bin_error=phase_error=formula_error=selected_error=real_error=0.
    for fold in FOLDS:
        chosen=frozen['decisions'][fold]['selected_candidate']; assert chosen in ('original_hgb','mixing_hgb')
        bounds=bounds_map[f'outer_{fold}']; context=read_csv(OUT/f'fold_{fold}'/'validation_inputs.csv')
        for seed in SEEDS:
            for arm in ARMS:
                original=None
                for obj in OBJECTIVES:
                    key=fold,seed,arm,obj; match=rows0.loc[rows0.fold.eq(fold)&rows0.seed.eq(seed)&rows0.arm.eq(arm)&rows0.objective.eq(obj)]
                    assert len(match)==1; record=match.iloc[0]; assert record.selected_candidate==chosen
                    f=read_csv(record.predictions_path); frames[key]=f
                    assert len(f)==(549 if fold=='main' else 365) and f.date.is_unique
                    pd.testing.assert_frame_equal(f[['date','observed_pm25']].reset_index(drop=True),context[['date','PM25']].rename(columns={'PM25':'observed_pm25'}).reset_index(drop=True),check_exact=True)
                    if fold in observations: pd.testing.assert_frame_equal(f[['date','observed_pm25']],observations[fold],check_exact=True)
                    else: observations[fold]=f[['date','observed_pm25']]
                    formula_error=max(formula_error,formula(f,bounds,context.PM25_lag1.to_numpy(float)))
                    if obj=='original_hgb': original=f
                    else:
                        pd.testing.assert_frame_equal(f[['base_prediction','gate_probability','mixing_fraction','original_prediction']],original[['base_prediction','gate_probability','mixing_fraction','original_prediction']],check_exact=True)
                    mode=chosen if obj=='training_selected' else obj
                    p,y,tail,raw=f.predicted_pm25.to_numpy(float),f.observed_pm25.to_numpy(float),f.tail_prediction.to_numpy(float),f.raw_tail_prediction.to_numpy(float)
                    assert np.isfinite(p).all() and (p>=0).all()
                    np.testing.assert_array_equal(f.tail_floor_applied.to_numpy(bool),raw<0 if mode=='mixing_hgb' else np.zeros(len(f),bool))
                    check(tail,np.maximum(0,raw) if mode=='mixing_hgb' else raw)
                    if mode=='original_hgb': check(p,f.original_prediction)
                    elif mode=='proxy_unrouted': check(p,f.PM_dilution_proxy); check(tail,f.PM_dilution_proxy)
                    else: check(p,f.base_prediction+f.mixing_fraction*(tail-f.base_prediction))
                    if mode=='proxy_routed': check(tail,f.PM_dilution_proxy)
                    if obj=='training_selected': selected_error=max(selected_error,check(f.select_dtypes('number'),frames[fold,seed,arm,chosen].select_dtypes('number')))
                    if arm=='real_only' and seed!=42: real_error=max(real_error,check(f.select_dtypes('number'),frames[fold,42,arm,obj].select_dtypes('number')))
                    vals=metrics(y,p)
                    for name,value in vals.items(): metric_error=max(metric_error,check(value,record[name]))
                    row={k:record[k] for k in KEYS}; row.update(selected_candidate=chosen,n_real=int(record.n_real),n_generated=int(record.n_generated),**vals); rows.append(row)
                    peak=int(np.argmax(y)); maximum=int(np.argmax(p))
                    peaks.append({**{k:record[k] for k in KEYS},'date':f.date.iloc[peak],'observed_pm25':float(y[peak]),'predicted_pm25':float(p[peak]),'error':float(p[peak]-y[peak])})
                    max_days.append({**{k:record[k] for k in KEYS},'maximum_predicted_date':f.date.iloc[maximum],'maximum_prediction':float(p[maximum]),'observed_at_maximum_predicted_date':float(y[maximum]),'error_at_maximum_predicted_date':float(p[maximum]-y[maximum]),'maximum_observed_date':f.date.iloc[peak],'maximum_observation':float(y[peak]),'prediction_at_maximum_observed_date':float(p[peak]),'error_at_maximum_observed_date':float(p[peak]-y[peak]),'maximum_prediction_occurs_on_maximum_observed_date':maximum==peak})
                    flags={name:(~f.raw_height_ratio_defined.to_numpy(bool) if name=='raw_height_ratio_undefined' else f[name].to_numpy(bool)) for name in FLAGS}
                    sr={**{k:record[k] for k in KEYS},**{name:int(mask.sum()) for name,mask in flags.items()}}
                    sr.update(raw_tail_min=float(raw.min()),raw_tail_max=float(raw.max()),max_final_prediction=float(p.max()),raw_proxy_min=float(f.PM_dilution_proxy.min()),raw_proxy_max=float(f.PM_dilution_proxy.max()))
                    safety.append(sr); flag=np.logical_or.reduce(list(flags.values()))
                    if flag.any(): safety_dates.append(f.loc[flag].assign(fold=fold,seed=seed,arm=arm,objective=obj))
                    for index,(lo,hi) in enumerate([(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                        mask=(y>lo)&(y<=hi); ee=p[mask]-y[mask]
                        val=dict(bin_index=index,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(ee**2))) if len(ee) else np.nan,bias=float(ee.mean()) if len(ee) else np.nan)
                        ref=bins0.loc[bins0.fold.eq(fold)&bins0.seed.eq(seed)&bins0.arm.eq(arm)&bins0.objective.eq(obj)&bins0.bin_index.eq(index)]; assert len(ref)==1
                        for name in ('n','rmse','bias'): bin_error=max(bin_error,check(val[name],ref.iloc[0][name]))
                        bins.append({**{k:record[k] for k in KEYS},**val})
                    delta=y-context.PM25_lag1.to_numpy(float)
                    for phase,pmask in [('rise',delta>0),('fall',delta<0),('unchanged',delta==0)]:
                        for band,bmask in [('all',np.ones(len(y),bool)),('high',y>75)]:
                            mask=pmask&bmask; ee=p[mask]-y[mask]
                            val=dict(phase=phase,band=band,n=int(mask.sum()),rmse=float(np.sqrt(np.mean(ee**2))) if len(ee) else np.nan,bias=float(ee.mean()) if len(ee) else np.nan,mae=float(abs(ee).mean()) if len(ee) else np.nan)
                            ref=phases0.loc[phases0.fold.eq(fold)&phases0.seed.eq(seed)&phases0.arm.eq(arm)&phases0.objective.eq(obj)&phases0.phase.eq(phase)&phases0.band.eq(band)]; assert len(ref)==1
                            for name in ('n','rmse','bias','mae'): phase_error=max(phase_error,check(val[name],ref.iloc[0][name]))
                            phases.append({**{k:record[k] for k in KEYS},**val})
    for fold in FOLDS:
        reference=frames[fold,42,'real_only','proxy_unrouted'].predicted_pm25
        for seed in SEEDS:
            for arm in ARMS:
                np.testing.assert_array_equal(reference.to_numpy(),frames[fold,seed,arm,'proxy_unrouted'].predicted_pm25.to_numpy())
    rows,bins,phases,peaks=map(pd.DataFrame,(rows,bins,phases,peaks))
    save('all_135_prediction_configurations_per_seed.csv',rows); save('all_675_concentration_bins_per_seed.csv',bins); save('all_810_phase_diagnostics_per_seed.csv',phases)
    save('all_fold_peak_dates_per_seed.csv',peaks); save('inner_metrics_complete.csv',inner); save('actual_fit_counts.csv',fits)
    save('all_135_numerical_protection_diagnostics.csv',pd.DataFrame(safety)); save('all_prediction_protection_flagged_dates.csv',pd.concat(safety_dates,ignore_index=True) if safety_dates else pd.DataFrame(columns=[*KEYS,'date']))
    save('all_135_maximum_prediction_day_vs_maximum_observation_day.csv',pd.DataFrame(max_days))
    checks=dict(prediction_files_recomputed=135,concentration_bins_recomputed=675,phase_rows_recomputed=810,
        maximum_metric_difference=metric_error,maximum_bin_difference=bin_error,maximum_phase_difference=phase_error,
        maximum_prediction_proxy_formula_difference=formula_error,selected_maximum_roundoff=selected_error,real_only_maximum_roundoff=real_error,
        observations_identical=True,base_gate_mixing_fraction_and_original_prediction_exact=True,
        nonnegative_floor_and_routing_formulas_verified=True,no_upper_prediction_clipping=True,
        raw_zero_height_ratio_nan_is_explicitly_allowed=True,unrouted_proxy_identical_across_all_arms_and_seeds_within_fold=True,
        saved_input_diagnostic_counts_and_ranges_verified=True,no_fit_or_model_load_in_report=True,**bound_checks)
    return rows,bins,phases,peaks,frames,protocol,frozen,done,checks,input_rows


def summarize(rows,fields=METRICS,groups=GROUPS):
    result=[]
    for key,g in rows.groupby(list(groups),sort=False):
        row=dict(zip(groups,key)); row.update(display_seed_slots=len(g),independent_models=1 if row.get('arm')=='real_only' else len(g))
        for field in fields: row[field+'_mean']=float(g[field].mean()); row[field+'_sd']=float(g[field].std(ddof=1))
        result.append(row)
    return pd.DataFrame(result)


def contrasts(rows):
    paired=[]; increment=[]
    for (fold,seed,arm),g in rows.groupby(['fold','seed','arm'],sort=False):
        g=g.set_index('objective'); old=g.loc['original_hgb']
        for obj in OBJECTIVES[1:]:
            row=dict(fold=fold,seed=seed,arm=arm,objective=obj)
            for field in METRICS:
                row[field+'_difference']=float(g.loc[obj,field]-old[field])
                if field.startswith('rmse'): row[field+'_change_pct']=float(100*(g.loc[obj,field]/old[field]-1))
            paired.append(row)
    paired=pd.DataFrame(paired); save('mixing_representation_vs_same_arm_original_per_seed.csv',paired)
    save('mixing_representation_vs_same_arm_original_mean_sd.csv',summarize(paired,[c for c in paired if c not in KEYS]))
    for (fold,seed,obj),g in rows.groupby(['fold','seed','objective'],sort=False):
        g=g.set_index('arm')
        for ref in ('real_only','bootstrap'):
            row=dict(fold=fold,seed=seed,objective=obj,reference=ref)
            for field in METRICS:
                row[field+'_difference']=float(g.loc['parent_epoch100',field]-g.loc[ref,field])
                if field.startswith('rmse'): row[field+'_change_pct']=float(100*(g.loc['parent_epoch100',field]/g.loc[ref,field]-1))
            increment.append(row)
    increment=pd.DataFrame(increment); save('GAN_increment_vs_same_method_controls_per_seed.csv',increment)
    save('GAN_increment_vs_same_method_controls_mean_sd.csv',summarize(increment,[c for c in increment if c not in ('fold','seed','objective','reference')],('fold','objective','reference')))


def figure_metrics(summary,frozen):
    fig,axes=plt.subplots(4,3,figsize=(180*MM,185*MM),sharex=True,sharey='row')
    fig.subplots_adjust(left=.10,right=.985,top=.865,bottom=.065,wspace=.18,hspace=.19)
    fields=('rmse_high','rmse_clean','bias_high','below_fraction_high')
    labels=('>75 RMSE/('+UNIT+')','≤75 RMSE/('+UNIT+')','>75平均偏差/('+UNIT+')','>75在线下日比例/%')
    for i,(field,label) in enumerate(zip(fields,labels)):
        low=[]; high=[]
        for j,fold in enumerate(FOLDS):
            ax=axes[i,j]
            for k,obj in enumerate(OBJECTIVES):
                g=summary.loc[summary.fold.eq(fold)&summary.objective.eq(obj)].set_index('arm').loc[list(ARMS)]
                scale=100 if field.startswith('below') else 1
                mean=g[field+'_mean'].to_numpy(float)*scale; sd=g[field+'_sd'].to_numpy(float)*scale
                ax.errorbar(np.arange(3)+(k-2)*.08,mean,yerr=sd,color=COLORS[k],marker=MARKERS[k],linestyle='none',markerfacecolor='white',markersize=2.7,markeredgewidth=.6,elinewidth=.55,capsize=1.1,capthick=.5)
                low.extend(mean-sd); high.extend(mean+sd)
            if j==0: ax.set_ylabel(label,labelpad=3)
            if i==0: ax.set_title(FOLD_LABELS[fold]+'\n训练内选定：'+LABELS[frozen['decisions'][fold]['selected_candidate']],fontsize=7,pad=5)
            ax.text(.025,.99,chr(97+i*3+j)+'.',transform=ax.transAxes,va='top',fontsize=7)
            ax.set_xticks(np.arange(3),['真实','重采样','GAN']); ax.set_xlim(-.35,2.35)
            if field=='bias_high': ax.axhline(0,color='.5',ls='--',lw=.5)
            if field.startswith('below'): ax.axhline(50,color='.5',ls='--',lw=.5)
            drawing.open_axes(ax)
        if field.startswith('rmse'): axes[i,0].set_ylim(0,max(high)*1.15)
        elif field=='bias_high': axes[i,0].set_ylim(min(-5,min(low)*1.17),max(3,max(high)*1.17))
        else: axes[i,0].set_ylim(0,100)
    handles=[Line2D([],[],color=c,marker=m,markerfacecolor='white',linestyle='none',markersize=3,label=LABELS[o]) for o,c,m in zip(OBJECTIVES,COLORS,MARKERS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.995),ncol=3,columnspacing=1.4,handletextpad=.5,labelspacing=.6,fontsize=7)
    return fig


def figure_scatter(frames):
    fig,axes=plt.subplots(2,2,figsize=(180*MM,166*MM),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.975,top=.95,bottom=.12,wspace=.16,hspace=.22)
    exported=[]; allvalues=np.concatenate([frames['main',42,'parent_epoch100',o][['observed_pm25','predicted_pm25']].to_numpy().ravel() for o in FIXED])
    upper=max(250,int(np.ceil(allvalues.max()/50)*50))
    for i,obj in enumerate(FIXED):
        ax=axes.flat[i]; f=frames['main',42,'parent_epoch100',obj]; y,p=f.observed_pm25.to_numpy(),f.predicted_pm25.to_numpy(); high=y>75; e=p[high]-y[high]
        ax.scatter(y[~high],p[~high],s=4,color='.67',alpha=.65,linewidths=0)
        ax.scatter(y[high],p[high],s=10,facecolors='none',edgecolors='black',linewidths=.5)
        ax.plot([0,upper],[0,upper],color='black',ls='--',lw=.55)
        ax.set(xlim=(0,upper),ylim=(0,upper)); ax.set_aspect('equal',adjustable='box'); ax.set_xticks(np.arange(0,upper+1,50)); ax.set_yticks(np.arange(0,upper+1,50))
        ax.set_title(LABELS[obj]+('（机制对照）' if obj.startswith('proxy') else ''),fontsize=7,pad=4)
        if i//2==1: ax.set_xlabel('观测PM₂.₅/('+UNIT+')',labelpad=3)
        if i%2==0: ax.set_ylabel('估计PM₂.₅/('+UNIT+')',labelpad=3)
        ax.text(.035,.97,chr(97+i)+'.',transform=ax.transAxes,va='top',fontsize=7)
        ax.text(.16,.955,f'>75 RMSE={np.sqrt(np.mean(e**2)):.2f}\n偏差={e.mean():.2f}',transform=ax.transAxes,va='top',fontsize=6.2,linespacing=1.05)
        drawing.open_axes(ax); exported.append(f.assign(objective=obj,arm='parent_epoch100',fixed_seed=42))
    handles=[Line2D([],[],marker='o',color='.67',linestyle='none',markersize=3,label='观测≤75'),Line2D([],[],marker='o',color='black',markerfacecolor='white',linestyle='none',markersize=3,label='观测>75'),Line2D([],[],color='black',ls='--',lw=.55,label='1∶1线')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.02),ncol=3,fontsize=7)
    save('main_GAN_seed42_all_four_scatter_predictions.csv',pd.concat(exported,ignore_index=True))
    return fig


def figure_peak(frames):
    fig,ax=plt.subplots(figsize=(180*MM,85*MM)); fig.subplots_adjust(left=.10,right=.985,top=.80,bottom=.22)
    f=frames['main',42,'parent_epoch100','original_hgb']; peak=pd.Timestamp(f.date.iloc[int(f.observed_pm25.argmax())]); mask=pd.to_datetime(f.date).between(peak-pd.Timedelta(days=5),peak+pd.Timedelta(days=5))
    window=f.loc[mask,['date','observed_pm25']].reset_index(drop=True); dates=pd.to_datetime(window.date)
    ax.plot(dates,window.observed_pm25,color='black',lw=1,marker='o',markersize=3,label='观测')
    raw=[]; summaries=[]; maximum=float(window.observed_pm25.max())
    for i,obj in enumerate(FIXED):
        predictions=[]
        for seed in SEEDS:
            z=frames['main',seed,'parent_epoch100',obj].loc[mask].copy(); pd.testing.assert_frame_equal(z[['date','observed_pm25']].reset_index(drop=True),window,check_exact=True)
            predictions.append(z.predicted_pm25.to_numpy(float)); raw.append(z.assign(fold='main',seed=seed,arm='parent_epoch100',objective=obj))
        p=np.stack(predictions); mean=p.mean(axis=0); lo=p.min(axis=0); hi=p.max(axis=0); maximum=max(maximum,float(hi.max()))
        ax.fill_between(dates,lo,hi,color=COLORS[i],alpha=.12,linewidth=0)
        ax.plot(dates,mean,color=COLORS[i],lw=.9,marker=MARKERS[i],markersize=3,markerfacecolor='white',label=LABELS[obj])
        summaries.append(window.assign(objective=obj,prediction_three_seed_mean=mean,prediction_seed_min=lo,prediction_seed_max=hi))
    ax.axvline(peak,color='.55',ls='--',lw=.6); ticks=dates.iloc[::2]; ax.set_xticks(ticks,[d.strftime('%m-%d') for d in ticks])
    upper=int(np.ceil(maximum/50)*50); ax.set_ylim(0,upper*1.03); ax.set_yticks(np.arange(0,upper+1,50))
    ax.set_xlabel('日期（2023年）',labelpad=4); ax.set_ylabel('PM₂.₅/('+UNIT+')',labelpad=4)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.27),ncol=3,frameon=False,fontsize=7); drawing.open_axes(ax)
    save('peak_process_all_four_methods_all_seeds.csv',pd.concat(raw,ignore_index=True)); save('peak_process_three_seed_mean_range.csv',pd.concat(summaries,ignore_index=True))
    return fig


def table(frame,fields,rename):
    return frame.loc[:,fields].rename(columns=rename).round(3).to_markdown(index=False)


def write_reports(summary,rows,phases,frozen,input_rows):
    work=summary.copy(); work['验证期']=work.fold.map(FOLD_LABELS); work['数据']=work.arm.map(ARM_LABELS); work['方法']=work.objective.map(LABELS); work['高值线下比例/%']=100*work.below_fraction_high_mean
    fields=['验证期','数据','方法','rmse_high_mean','rmse_clean_mean','bias_high_mean','高值线下比例/%','peak_prediction_mean']; renames=dict(rmse_high_mean='>75 RMSE',rmse_clean_mean='≤75 RMSE',bias_high_mean='>75偏差',peak_prediction_mean='真实最高日预测')
    parent=table(work.loc[work.arm.eq('parent_epoch100')],fields,renames); all_table=table(work,fields,renames)
    choices='；'.join(FOLD_LABELS[f]+'：'+LABELS[frozen['decisions'][f]['selected_candidate']] for f in FOLDS)
    guards=[]
    for fold in FOLDS:
        d=frozen['decisions'][fold]; c=d['comparison']
        for outcome in c['outcomes']: guards.append(dict(fold=fold,candidate=c['candidate'],eligible=c['eligible'],selected=d['selected_candidate'],fallback=d['fallback'],mean_high_ratio=c['mean_high_ratio'],mean_abs_bias_ratio=c['mean_abs_bias_ratio'],score=c['score'],**outcome))
    save('chronological_inner_guards_all_years.csv',pd.DataFrame(guards))
    p=summary.loc[summary.arm.eq('parent_epoch100')].set_index(['fold','objective']); main=p.loc['main']
    actual=f"物化约束GAN臂主验证期，稀释特征HGB的>75 RMSE为{main.loc['mixing_hgb','rmse_high_mean']:.3f}，原HGB为{main.loc['original_hgb','rmse_high_mean']:.3f}；普通日RMSE由{main.loc['original_hgb','rmse_clean_mean']:.3f}变为{main.loc['mixing_hgb','rmse_clean_mean']:.3f}。真实最高日观测231.2，新旧预测均值分别为{main.loc['mixing_hgb','peak_prediction_mean']:.2f}和{main.loc['original_hgb','peak_prediction_mean']:.2f}，峰值低估未改善。2021验证期高值RMSE有所下降，但主验证期未复现。三个折均未达到完整训练内门槛，均保留原HGB。"
    brief=f"""# 混合层稀释代理对照

2026-10-15。完成25次新HGB尾部拟合（内层4、外层21），新增GAN与风险分类器均为0。完成135个外层配置、675个浓度分段和810个事后升降阶段诊断。

{actual}

{parent}

单位μg/m³；偏差为预测减观测。表为三个显示种子槽位均值；真实数据臂同折同方法复用一个seed42实际模型。选定方案：{choices}。纯代理量与“代理量+原路由”是0拟合机制对照，不参与选择。物化约束GAN的既有验收不变，新增特征是边界层稀释统计代理，不能称为质量守恒或完整化学反应模型。本轮属于已查看验证期上的探索性比较，没有重新评分旧测试集或替换原方案。

主折纯代理量的高值低估比例为{100*main.loc['proxy_unrouted','below_fraction_high_mean']:.1f}%，比原HGB的{100*main.loc['original_hgb','below_fraction_high_mean']:.1f}%更接近50%；但高值RMSE反而升至{main.loc['proxy_unrouted','rmse_high_mean']:.2f}。红圈点分到1∶1两侧并不足以证明预测准确，偏差较小也可能伴随更大的离散误差。纯代理同一折所有数据臂、种子预测完全相同，因为验证输入与边界固定；其零SD和零GAN增量由定义决定，不代表学到了稳定规律。
"""
    phase_summary=summarize(phases,['n','rmse','bias','mae'],('fold','arm','objective','phase','band')); save('all_270_phase_groups_three_seed_mean_sd.csv',phase_summary)
    ph=phase_summary.loc[phase_summary.arm.eq('parent_epoch100')&phase_summary.band.eq('high')&phase_summary.objective.isin(FIXED)].copy()
    ph['验证期']=ph.fold.map(FOLD_LABELS); ph['方法']=ph.objective.map(LABELS); ph['阶段']=ph.phase.map(dict(rise='上升',fall='下降',unchanged='持平'))
    ph_table=table(ph,['验证期','方法','阶段','n_mean','rmse_mean','bias_mean'],dict(n_mean='日数',rmse_mean='RMSE',bias_mean='偏差'))
    increments=[]
    for fold in FOLDS:
        for obj in OBJECTIVES:
            g=summary.loc[summary.fold.eq(fold)&summary.objective.eq(obj)].set_index('arm'); r={'验证期':FOLD_LABELS[fold],'方法':LABELS[obj]}
            for ref,label in [('real_only','真实'),('bootstrap','重采样')]:
                r['高值ΔRMSE vs'+label]=float(g.loc['parent_epoch100','rmse_high_mean']-g.loc[ref,'rmse_high_mean']); r['普通日ΔRMSE vs'+label]=float(g.loc['parent_epoch100','rmse_clean_mean']-g.loc[ref,'rmse_clean_mean'])
            increments.append(r)
    increments=pd.DataFrame(increments); save('GAN_mean_differences_vs_both_controls.csv',increments)
    safety=input_rows[['stage','current_height_floor_applied','previous_height_floor_applied','raw_height_ratio_undefined','ratio_clip_low','ratio_clip_high']].groupby('stage',sort=False).sum().reset_index(); save('input_protection_counts_by_stage.csv',safety)
    complete=brief+f"""
## 输入与流程

原base、gate及路由全部冻结，读取原history26；新HGB尾部读取29列，在原26列后增加真实BLH_lag1、−log(r)、PM25_lag1×r。推理wrapper输入为原26列+真实BLH_lag1，在wrapper内派生其余两列。r=clip[max(H前日,floor)/max(H当日,floor),r_min,r_max]。floor为相应完整真实训练前缀最小BLH，r_min/r_max为该前缀全部相邻日比值的最小/最大；包含开头7个上下文日。7次边界计算对应5个唯一截止日期，无验证期调参。

合成端点当前BLH沿用旧GAN的float32字段，前日BLH及PM历史从context_id对应真实前日读取；未重写原BLH或生成字段，未新增独立污染过程。真实flat8权重仅在原真实行内归一，合成每条0.25；HGB参数固定。mixing_hgb的原始tail做非负floor，不设置预测上限。路由代理以原base和混合系数组合稀释代理；纯代理直接输出PM25_lag1×r，两者均只作机制诊断，不能凭某一日更接近观测宣布采用。

## 训练内筛选

仅mixing_hgb可入选。相应折两个更早真实年度，任一年高值RMSE比例≤1.05、两年均值≤0.98；任一年整体RMSE≤1.05、普通日RMSE≤1.10；两年平均绝对高值偏差比例≤0.95。原绝对偏差<1时要求不恶化并排除相对偏差均值。全条件成立才采用，否则回退原HGB。冻结选择在外层前完成；三个折均回退，不能根据外层2021局部结果重新选择。内层20行包含5个路由×4固定对照，同年度共用一个新tail，所以实际内层仅4次拟合。135外层配置=3折×3显示种子×3数据臂×5分支，选定分支只复用。

## 全部数据臂

{all_table}

## 高值上升与下降阶段（事后诊断）

阶段定义为当日观测减前日已观测PM：大于0为上升、小于0为下降、等于0为持平。阶段标签含当日目标，严格只作事后诊断，不进输入、路由、选择或新评价集。下面是GAN臂的完整高值阶段，空组指标为NaN。

{ph_table}

主验证期高值事后上升组23日、下降组10日。原HGB与新特征HGB在上升组RMSE分别43.507、44.052，在下降组分别21.301、19.676 μg/m³。上升组误差更大是本次观察到的描述性现象；阶段含当日观测，不能作为推理时已知信息，也不能仅凭这组比较断言错位根因。

## 物化约束与GAN增量

既有GAN的DI/RI统计方向、定义一致性、域范围、峰值上限、精确AP配额验收保持，未新增GAN训练。RI仍是NO₂+MDA8代理。PM×BLH比例没有显式排放、输送、沉降和化学生成，不能称为闭合质量守恒；BLH及其比值是统计代理量。纯代理误差较大，说明“按边界层厚度直接缩放前日PM”这一简单关系不足以代表实际日变化；该对照不构成对所有物理方法的否定。

同数据臂的新旧HGB差异反映新增表示；同方法的GAN减真实/重采样才是合成数据增量。以下差值为描述性结果，负值表示GAN误差较小，不代表显著性。

{increments.round(3).to_markdown(index=False)}

## 数值保护与完整性

{safety.to_markdown(index=False)}

以上为32份输入文件的行计数总和，同年度/折的上下文可能重复，不能解释为独立日期数。本轮未出现当前BLH=0的输入，未定义原始比值计数为0；生成输入中4行当前BLH低于相应训练floor，比例下限和上限保护各2行。原GAN的域规则允许当前BLH=0，因此实现仍保留该情形的处理：原始前日/当日比值标记为未定义NaN，保留原始字段，派生比值用训练floor及比例clip获得有限值，不把NaN改写成观测或删行。all_input_floor_clip_or_undefined_raw_ratio_rows.csv保留全部受保护输入行及上下文；all_prediction_protection_flagged_dates.csv保留全部验证日期的保护标记。所有135配置还保存最高预测日期与真实最高日期，不把输出变高等同于峰值预测变准。

全部135份预测、675浓度分段、810阶段指标均由报告独立复算，同时检查原base/gate/混合系数、原预测、floor及代理公式、选定分支映射、7份边界和32份输入。主验证期>75仅33日，>150三个折分别3、2、7日；三槽SD是来源差异描述，不是置信区间。任务仍是使用当日环境及t−1以前观测的同日估计。
"""
    (REPORT/'简短汇报.md').write_text(brief,encoding='utf-8'); (REPORT/'完整结果.md').write_text(complete,encoding='utf-8')
    captions=f"""图1 三个验证折、全部数据臂的混合层代理对照。行分别为观测>75 μg/m³的RMSE、观测≤75的RMSE、高值平均偏差、低估比例；列为三个验证期。点与误差棒为三个显示槽位均值±样本SD。真实数据臂同折同方法仅一个实际模型，重复槽不代表独立重复。5种标记含4固定方法与训练内选定映射；{choices}。50%虚线仅为符号平衡，接近50%不能替代误差大小。135配置全部纳入，无外层挑选。

图2 主验证期GAN臂固定seed42，四个固定对照的549日共同轴散点。灰点观测≤75，空心点观测>75，虚线1∶1。坐标上限自动覆盖所有点并保持等比例，不截除纯代理量的较高估计。图内指标为33个高值日的固定seed42结果；训练内选定与原HGB相同，不重复画。两个纯代理分支是不可选择的机制对照。

图3 主验证期GAN臂真实最高日±5日过程。观测为黑线，其余为三来源种子逐日均值；淡色范围为最小—最大，不是置信区间。竖虚线为真实最高日。窗口按事后已知最高观测日固定，仅作过程诊断，不形成新评分集；纵轴覆盖所有曲线。真实与重采样臂所有逐日预测、最大预测日期及分阶段指标保留于表格。本轮未新训练GAN，新增物化表示不保证完全机理一致性。
"""
    (REPORT/'图注.md').write_text(captions,encoding='utf-8')


def main():
    if not (OUT/'experiment_complete.json').exists(): raise RuntimeError('Wait for complete fitting.')
    FIGURES.mkdir(parents=True,exist_ok=True)
    rows,bins,phases,peaks,frames,protocol,frozen,done,checks,input_rows=completed_data()
    summary=summarize(rows); save('all_45_groups_three_seed_mean_sd.csv',summary); contrasts(rows); write_reports(summary,rows,phases,frozen,input_rows)
    drawing.style(); figures=[('Fig01_三验证期稀释代理与数据臂完整对照',figure_metrics(summary,frozen)),('Fig02_主验证期GAN固定种子四方法共同轴散点',figure_scatter(frames)),('Fig03_最高浓度过程时序',figure_peak(frames))]
    dimensions=[]
    for name,fig in figures:
        for ext in ('png','svg'): fig.savefig(FIGURES/(name+'.'+ext),dpi=600)
        dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM)); plt.close(fig)
    HASHES[str(Path(__file__))]=sha(__file__); assert all(sha(path)==digest for path,digest in HASHES.items())
    audit=dict(status='passed',checks=checks,actual_new_tail_fits=25,new_GAN_fits=0,new_gate_fits=0,
        source_sha256=HASHES,source_files_unchanged=True,output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name!='report_integrity_audit.json'},
        figures=dimensions,font_size_pt=7,raster_dpi=600,pdf_written=False,no_outer_selection=True,no_incumbent_replacement=True,independent_real_only_model_per_fold_method=1,visual_review_required=True)
    (REPORT/'report_integrity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(dict(status='passed',prediction_files=135,bins=675,phases=810,figures=3,checks=checks),ensure_ascii=False))


if __name__=='__main__': main()
