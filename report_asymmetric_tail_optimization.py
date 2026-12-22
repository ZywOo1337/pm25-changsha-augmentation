"""Read-only asymmetric-tail report and fixed MSE/q75/asymmetric comparison."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_quantile_tail_optimization as qr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/asymmetric_tail_optimization_20261014'
QOUT=ROOT/'outputs/quantile_tail_optimization_20261014'
REPORT,FIGURES=OUT/'report',OUT/'report/figures'
ASYM='asymmetric_squared_3to1'
OBJECTIVES=('squared_error',ASYM,'training_selected')
COMBINED=('squared_error','quantile_0p75',ASYM)
FOLDS,SEEDS,ARMS,KEYS,GROUPS,METRICS=qr.FOLDS,qr.SEEDS,qr.ARMS,qr.KEYS,qr.GROUPS,qr.METRICS
MM,UNIT,HASHES=qr.MM,qr.UNIT,{}
LABELS={'squared_error':'平方损失','quantile_0p75':'固定q75',ASYM:'固定不对称3:1','training_selected':'训练内选定'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path=Path(path);HASHES[str(path)]=sha(path)
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    path=Path(path);HASHES[str(path)]=sha(path)
    return pd.read_csv(path,float_precision='round_trip')


def save(name,frame):frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def load_complete():
    if not (OUT/'experiment_complete.json').exists():return None
    done=read_json(OUT/'experiment_complete.json')
    if not done.get('completed'):return None
    metrics,bins=read_csv(OUT/'validation_metrics.csv'),read_csv(OUT/'concentration_bin_metrics.csv')
    frozen=read_json(OUT/'inner_selection_frozen.json')
    guards=read_csv(OUT/'inner_comparisons.csv');inner=read_csv(OUT/'inner_metrics.csv')
    protocol=read_json(OUT/'protocol_before_fitting.json')['protocol']
    fits=read_csv(OUT/'fit_counts.csv');pairings=read_json(OUT/'outer_pairing_audits.json')
    assert len(metrics)==done['prediction_rows']==108 and len(bins)==done['bin_rows']==540
    assert not metrics.duplicated(list(KEYS)).any() and not bins.duplicated([*KEYS,'bin_index']).any()
    assert set(metrics.objective)==set(OBJECTIVES) and set(metrics.arm)==set(ARMS)
    assert set(metrics.seed)==set(SEEDS) and set(metrics.fold)==set(FOLDS)
    assert metrics.groupby(list(GROUPS)).seed.nunique().eq(3).all() and np.isfinite(metrics[list(METRICS)]).all().all()
    pd.testing.assert_series_equal(bins.groupby(list(KEYS)).n.sum().sort_index(),metrics.set_index(list(KEYS)).n.sort_index(),check_names=False)
    assert done['new_GAN_fits']==0 and done['GAN_models_reused']==18
    assert done['new_inner_regressor_fits']==4 and done['new_inner_gate_fits']==done['new_outer_gate_fits']==0
    assert done['new_outer_regressor_fits']==int(fits.new_regressor_fits.sum()) and fits.new_gate_fits.eq(0).all()
    assert done['only_inner_selection'] and not done['old_test_scored'] and not done['old_incumbents_replaced']
    assert frozen['original_spec_fixed'] and frozen['only_real_data_used'] and frozen['no_outer_data_used'] and frozen['no_penalty_search']
    assert protocol['fixed_underprediction_penalty']==3. and protocol['overprediction_penalty']==1.
    assert protocol['synthetic_weight']==.25 and protocol['altered_HGB_param_names']==['loss']
    assert len(pairings)==36
    for p in pairings:
        assert sha(Path(p['source'])/'predictor.joblib')==p['source_model_sha256']
        assert p['synthetic_per_row_weight']==.25
        assert np.isclose(p['real_weight_total'],p['n_real'])
        assert p['helper_audit']['changed_params']==['loss']
    for fold in FOLDS:
        assert metrics.loc[metrics.fold.eq(fold)].selected_objective.eq(frozen['decisions'][fold]['selected_objective']).all()
        assert bool(guards.loc[guards.fold.eq(fold)].guard_passed.all())==frozen['decisions'][fold]['all_inner_guards_passed']
    qdone=read_json(QOUT/'experiment_complete.json');assert qdone['completed']
    qmetrics,qbins=read_csv(QOUT/'validation_metrics.csv'),read_csv(QOUT/'concentration_bin_metrics.csv')
    qfrozen=read_json(QOUT/'inner_selection_frozen.json')
    for name,current,previous in [('metrics',metrics,qmetrics),('bins',bins,qbins)]:
        a=current.loc[current.objective.eq('squared_error')].sort_values(list(KEYS)+(['bin_index'] if name=='bins' else []))
        b=previous.loc[previous.objective.eq('squared_error')].sort_values(list(KEYS)+(['bin_index'] if name=='bins' else []))
        columns=[*KEYS,*METRICS] if name=='metrics' else [*KEYS,'bin_index','n','rmse','bias','below_fraction']
        pd.testing.assert_frame_equal(a[columns].reset_index(drop=True),b[columns].reset_index(drop=True),check_exact=True)
    return metrics,bins,frozen,guards,done,pd.DataFrame(pairings),qmetrics,qbins,qfrozen


def aggregate(metrics,pairings):
    rows=metrics.copy();hashes=[]
    for r in rows.itertuples():
        p=pairings.loc[pairings.fold.eq(r.fold)&pairings.seed.eq(r.seed)&pairings.arm.eq(r.arm)].iloc[0]
        target=r.selected_objective if r.objective=='training_selected' else r.objective
        hashes.append(p.new_tail_hash if target==ASYM else p.source_tail_hash)
    rows['independent_tail_hash']=hashes
    specs={'saved_seed_slots':('seed','nunique'),'independent_tail_models':('independent_tail_hash','nunique')}
    for c in qr.drawing.COUNTS:specs[c]=(c,'first')
    for c in METRICS:specs[c+'_mean'],specs[c+'_sd']=(c,'mean'),(c,'std')
    summary=rows.groupby(list(GROUPS),as_index=False,sort=False).agg(**specs)
    assert summary.loc[summary.arm.eq('real_only')].independent_tail_models.eq(1).all()
    save('validation_per_seed.csv',rows);save('all_three_seed_slots_mean_sd.csv',summary)
    save('outer_pairing_audits_table.csv',pairings.drop(columns='helper_audit'))
    return summary


def contrasts(metrics):
    base=metrics.loc[metrics.objective.eq('squared_error')].drop(columns='objective')
    parts=[]
    for obj in (ASYM,'training_selected'):
        parts.append(qr.pair_compare(metrics,base,metrics.loc[metrics.objective.eq(obj)].drop(columns='objective'),obj+'_vs_fixed_MSE',['fold','seed','arm']))
    pairs=pd.concat(parts,ignore_index=True);summary=qr.summarize_pairs(pairs,['contrast','fold','arm'])
    save('objective_contrasts_per_seed.csv',pairs);save('objective_contrasts_mean_sd.csv',summary)
    return summary


def reload_predictions_and_bins(metrics,bins,frozen):
    # This explicitly requested read-only reload uses the existing feature
    # implementation; its loader excludes old test rows before field reading.
    import run_high_concentration_optimization as prev
    import joblib
    from threadpoolctl import threadpool_limits
    data=prev.load_data();assert data.date.max()<=pd.Timestamp('2023-08-31')
    predictions,observations,peaks={}, {}, []
    max_prediction_difference,max_bin_difference=0.,0.
    source_hash_checks={}
    with threadpool_limits(4):
        for r in metrics.itertuples():
            folder=OUT/f'fold_{r.fold}/seed_{r.seed}/{r.arm}/{r.objective}'
            frame=read_csv(folder/'predictions.csv');model_path=folder/'predictor.joblib'
            HASHES[str(model_path)]=sha(model_path);blob=joblib.load(model_path);model=blob['model']
            start,end,_=prev.FOLDS[r.fold];validation=data[data.date.gt(start)&data.date.le(end)]
            assert blob['feature_names']==prev.FEATURES['environment_history_26'] and len(frame)==len(validation)==r.n
            assert frame.date.tolist()==validation.date.dt.strftime('%Y-%m-%d').tolist()
            np.testing.assert_array_equal(frame.observed_pm25,validation.PM25)
            actual=model.predict_components(validation[blob['feature_names']].to_numpy(float))
            for column,values in zip(['predicted_pm25','base_prediction','tail_prediction','gate_probability','mixing_fraction'],actual):
                difference=float(np.max(np.abs(frame[column].to_numpy()-values)));max_prediction_difference=max(max_prediction_difference,difference)
                np.testing.assert_allclose(frame[column],values,rtol=0,atol=1e-10)
            key=(r.fold,r.seed,r.arm,r.objective);predictions[key]=frame
            observed=frame[['date','observed_pm25']]
            if r.fold in observations:pd.testing.assert_frame_equal(observed,observations[r.fold],check_exact=True)
            else:observations[r.fold]=observed
            y,p=frame.observed_pm25.to_numpy(float),frame.predicted_pm25.to_numpy(float);error=p-y
            for tag,mask in [('all',np.ones(len(y),bool)),('clean',y<=75),('pollution',y>75),('gt115',y>115),('gt150',y>150)]:
                np.testing.assert_allclose(getattr(r,'rmse_'+tag),np.sqrt(np.mean(error[mask]**2)),rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(getattr(r,'bias_'+tag),error[mask].mean(),rtol=1e-12,atol=1e-10)
                if tag in ('pollution','gt115','gt150'):np.testing.assert_allclose(getattr(r,'below_fraction_'+tag),np.mean(error[mask]<0),atol=1e-15,rtol=0)
            rows=bins.loc[(bins[list(KEYS)]==pd.Series(dict(zip(KEYS,key)))).all(axis=1)].sort_values('bin_index')
            assert len(rows)==5
            for b,(lo,hi) in zip(rows.itertuples(),[(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                mask=(y>lo)&(y<=hi);e=error[mask];assert b.n==mask.sum()
                if len(e):
                    for field,value in [('rmse',np.sqrt(np.mean(e**2))),('bias',e.mean()),('below_fraction',np.mean(e<0))]:
                        d=abs(getattr(b,field)-value);max_bin_difference=max(max_bin_difference,d);np.testing.assert_allclose(getattr(b,field),value,rtol=1e-12,atol=1e-10)
            source_hash_checks[key]=(joblib.hash(model.base),joblib.hash(model.gate))
            if r.fold=='main':
                c=frame.loc[frame.date.eq('2023-01-10')].iloc[0];assert c.observed_pm25==231.2
                peaks.append(dict(fold=r.fold,seed=r.seed,arm=r.arm,objective=r.objective,observed_pm25=c.observed_pm25,
                    predicted_pm25=c.predicted_pm25,error=c.predicted_pm25-c.observed_pm25,base_prediction=c.base_prediction,
                    tail_prediction=c.tail_prediction,gate_probability=c.gate_probability,mixing_fraction=c.mixing_fraction))
    for key,frame in predictions.items():
        fold,seed,arm,obj=key;base=predictions[(fold,seed,arm,'squared_error')]
        assert source_hash_checks[key]==source_hash_checks[(fold,seed,arm,'squared_error')]
        for c in ['base_prediction','gate_probability','mixing_fraction']:np.testing.assert_array_equal(frame[c],base[c])
        if obj=='training_selected':pd.testing.assert_frame_equal(frame,predictions[(fold,seed,arm,frozen['decisions'][fold]['selected_objective'])],check_exact=True)
        if arm=='real_only':pd.testing.assert_frame_equal(frame,predictions[(fold,42,arm,obj)],check_exact=True)
    save('peak_20230110_all_seeds_and_arms.csv',pd.DataFrame(peaks))
    audit=dict(reloaded_models=108,verified_bins=540,maximum_prediction_difference=max_prediction_difference,
        maximum_bin_difference=max_bin_difference,base_and_gate_hashes_exact=True,base_gate_probabilities_and_mixing_exact=True,
        selected_predictions_match_frozen_source=True,real_only_three_seed_slots_identical=True,
        observations_sha256={f:hashlib.sha256(v.to_csv(index=False).encode()).hexdigest() for f,v in observations.items()})
    return predictions,pd.DataFrame(peaks),audit


def combined_data(metrics,bins,qmetrics,qbins):
    all_metrics=pd.concat([metrics.loc[metrics.objective.isin(['squared_error',ASYM])],qmetrics.loc[qmetrics.objective.eq('quantile_0p75')]],ignore_index=True)
    all_bins=pd.concat([bins.loc[bins.objective.isin(['squared_error',ASYM])],qbins.loc[qbins.objective.eq('quantile_0p75')]],ignore_index=True)
    specs={'saved_seed_slots':('seed','nunique')}
    for c in qr.drawing.COUNTS:specs[c]=(c,'first')
    for c in METRICS:specs[c+'_mean'],specs[c+'_sd']=(c,'mean'),(c,'std')
    summary=all_metrics.groupby(list(GROUPS),as_index=False,sort=False).agg(**specs)
    summary['independent_training_repetitions']=np.where(summary.arm.eq('real_only'),1,3)
    save('combined_three_loss_per_seed.csv',all_metrics);save('combined_three_loss_mean_sd.csv',summary)
    pairs=[];base=all_metrics.loc[all_metrics.objective.eq('squared_error')].drop(columns='objective')
    for objective in COMBINED[1:]:pairs.append(qr.pair_compare(all_metrics,base,all_metrics.loc[all_metrics.objective.eq(objective)].drop(columns='objective'),objective+'_vs_fixed_MSE',['fold','seed','arm']))
    paired=pd.concat(pairs,ignore_index=True);paired_summary=qr.summarize_pairs(paired,['contrast','fold','arm'])
    save('combined_fixed_loss_contrasts_per_seed.csv',paired);save('combined_fixed_loss_contrasts_mean_sd.csv',paired_summary)
    return all_metrics,all_bins,summary,paired_summary


def figure_metrics(summary):
    part=summary.loc[summary.arm.eq('parent_epoch100')].set_index(['objective','fold'])
    fig,axes=plt.subplots(2,2,figsize=(160*MM,140*MM));fig.subplots_adjust(left=.13,right=.97,bottom=.105,top=.975,wspace=.36,hspace=.34)
    fields=['rmse_pollution','bias_pollution','below_fraction_pollution','rmse_clean']
    labels=['PM₂.₅>75 RMSE/('+UNIT+')','PM₂.₅>75平均偏差/('+UNIT+')','PM₂.₅>75估计低于观测的比例','PM₂.₅≤75 RMSE/('+UNIT+')']
    for i,(ax,field,ylabel) in enumerate(zip(axes.ravel(),fields,labels)):
        bounds=[]
        for objective,marker,offset in zip(COMBINED,('o','s','^'),(-.11,0,.11)):
            p=part.loc[objective].loc[list(FOLDS)];y,sd=p[field+'_mean'].to_numpy(),p[field+'_sd'].to_numpy();bounds.extend(np.r_[y-sd,y+sd])
            ax.errorbar(np.arange(3)+offset,y,yerr=sd,fmt=marker,color='black',markerfacecolor='white',markersize=3.,markeredgewidth=.5,capsize=1.3,capthick=.5,elinewidth=.5)
        if field.startswith('rmse'):ax.set_ylim(0,np.ceil(max(bounds)/10)*10+3)
        elif field.startswith('bias'):
            ax.set_ylim(np.floor(min(bounds)/10)*10-3,max(5,np.ceil(max(bounds)/10)*10+3));ax.axhline(0,color='black',ls=(0,(4,3)),lw=.5)
        else:ax.set_ylim(0,1.05)
        ax.set_xlim(-.4,2.4);ax.set_xticks(range(3),['主验证','2020','2021']);ax.set_ylabel(ylabel,labelpad=3)
        ax.text(.035,.96,chr(97+i)+'.',transform=ax.transAxes,va='top');qr.drawing.open_axes(ax)
    axes[0,0].legend(handles=[Line2D([],[],color='black',marker=m,linestyle='none',markerfacecolor='white',markersize=3.,markeredgewidth=.5,label=LABELS[o]) for o,m in zip(COMBINED,('o','s','^'))],loc='lower left',bbox_to_anchor=(.02,.04),borderpad=0,labelspacing=.45)
    return fig


def figure_bins(all_bins):
    data=all_bins.loc[all_bins.fold.eq('main')&all_bins.arm.eq('parent_epoch100')].groupby(['objective','bin_index'],as_index=False).agg(
        n=('n','first'),rmse_mean=('rmse','mean'),rmse_sd=('rmse','std'),bias_mean=('bias','mean'),bias_sd=('bias','std'),below_fraction_mean=('below_fraction','mean'))
    save('combined_main_parent100_bins.csv',data)
    fig=plt.figure(figsize=(160*MM,159*MM));axes=[fig.add_axes([.10,.55,.87,.435]),fig.add_axes([.10,.075,.87,.43])]
    for i,field in enumerate(['rmse','bias']):
        ax=axes[i];bounds=[]
        for obj,marker,line,offset in zip(COMBINED,('o','s','^'),('-','--',':'),(-.035,0,.035)):
            p=data.loc[data.objective.eq(obj)].sort_values('bin_index');y,sd=p[field+'_mean'].to_numpy(),p[field+'_sd'].to_numpy();bounds.extend(np.r_[y-sd,y+sd])
            ax.errorbar(np.arange(5)+offset,y,yerr=sd,color='black',marker=marker,linestyle=line,lw=.65,markersize=3.,markerfacecolor='white',markeredgewidth=.5,capsize=1.3,capthick=.5,elinewidth=.5)
        ax.set_xlim(-.42,4.42);ax.set_xticks(range(5),['≤35','(35,75]','(75,115]','(115,150]','>150']);ax.set_xlabel('观测浓度区间/('+UNIT+')',labelpad=3)
        ax.set_ylabel(('RMSE' if i==0 else '平均偏差')+'/('+UNIT+')',labelpad=3);ax.text(.025,.975,chr(97+i)+'.',transform=ax.transAxes,va='top');qr.drawing.open_axes(ax)
        if i==0:
            ax.set_ylim(0,np.ceil(max(bounds)/25)*25+10)
            for x,n in enumerate(data.loc[data.objective.eq('squared_error')].n):ax.text(x,.94,f'$n$={n}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=6.5)
            ax.legend(handles=[Line2D([],[],color='black',marker=m,linestyle=l,markerfacecolor='white',markersize=3.,markeredgewidth=.5,lw=.65,label=LABELS[o]) for o,m,l in zip(COMBINED,('o','s','^'),('-','--',':'))],loc='upper left',bbox_to_anchor=(.025,.80),borderpad=0,handlelength=2.4,labelspacing=.45)
        else:ax.set_ylim(np.floor(min(bounds)/25)*25-5,max(15,np.ceil(max(bounds)/10)*10+5));ax.axhline(0,color='black',lw=.5,ls=(0,(4,3)))
    return fig


def figure_scatter(predictions,combined,frozen,qfrozen):
    frames=[predictions[('main',42,'parent_epoch100',o)] if o!='quantile_0p75' else read_csv(QOUT/'fold_main/seed_42/parent_epoch100/quantile_0p75/predictions.csv') for o in COMBINED]
    maximum=max(max(f.observed_pm25.max(),f.predicted_pm25.max()) for f in frames);minimum=min(0,min(f.predicted_pm25.min() for f in frames));limit=(np.floor(minimum/25)*25,np.ceil(maximum/25)*25)
    fig,axes=plt.subplots(2,2,figsize=(160*MM,140*MM));fig.subplots_adjust(left=.115,right=.97,bottom=.10,top=.975,wspace=.36,hspace=.36)
    for i,(ax,frame,obj) in enumerate(zip([axes[0,0],axes[0,1],axes[1,0]],frames,COMBINED)):
        high=frame.observed_pm25.gt(75);ax.scatter(frame.loc[~high,'observed_pm25'],frame.loc[~high,'predicted_pm25'],s=4.,c='.65',alpha=.6,linewidths=0)
        ax.scatter(frame.loc[high,'observed_pm25'],frame.loc[high,'predicted_pm25'],s=9.,facecolors='none',edgecolors='black',linewidths=.5)
        ax.plot(limit,limit,color='black',ls='--',lw=.65);ax.set_xlim(limit);ax.set_ylim(limit);ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('观测PM₂.₅/('+UNIT+')',labelpad=3);ax.set_ylabel('估计PM₂.₅/('+UNIT+')',labelpad=3);ax.text(.035,.96,chr(97+i)+'.',transform=ax.transAxes,va='top')
        row=combined.loc[combined.fold.eq('main')&combined.seed.eq(42)&combined.arm.eq('parent_epoch100')&combined.objective.eq(obj)].iloc[0]
        ax.text(.035,.86,f'>75 RMSE={row.rmse_pollution:.2f}\n偏差={row.bias_pollution:.2f}\n低估日比例={row.below_fraction_pollution:.1%}',transform=ax.transAxes,va='top',linespacing=1.35)
        adopt=False if obj=='squared_error' else (qfrozen if obj=='quantile_0p75' else frozen)['decisions']['main']['selected_objective']==obj
        label=LABELS[obj]+('（内层采用）' if adopt else '（消融）' if obj!='squared_error' else '')
        ax.text(.96,.04,label,transform=ax.transAxes,ha='right',va='bottom',fontsize=6.5);qr.drawing.open_axes(ax)
    axes[1,1].set_axis_off();axes[1,1].legend(handles=[Line2D([],[],color='.65',marker='o',markersize=2.,linestyle='none',label='观测≤75'),Line2D([],[],color='black',marker='o',markerfacecolor='white',markersize=3.,linestyle='none',label='观测>75'),Line2D([],[],color='black',ls='--',lw=.65,label='1:1')],loc='center',labelspacing=.6)
    save('combined_fixed_seed42_scatter_data.csv',pd.concat([f.assign(objective=o) for f,o in zip(frames,COMBINED)],ignore_index=True))
    return fig


def write_reports(changes,frozen,guards,done,peak,combined_summary,combined_changes,qfrozen):
    selected='；'.join(qr.drawing.FOLD_LABELS[f]+('采用3:1' if r['selected_objective']==ASYM else '保留平方损失，3:1仅固定消融') for f,r in frozen['decisions'].items())
    primary=changes.loc[changes.arm.eq('parent_epoch100')&changes.contrast.eq(ASYM+'_vs_fixed_MSE')]
    save('primary_parent100_asymmetric_vs_MSE.csv',primary)
    cols=['fold','rmse_all_change_pct_mean','rmse_pollution_change_pct_mean','rmse_gt115_change_pct_mean','rmse_gt150_change_pct_mean','rmse_clean_change_pct_mean','bias_pollution_difference_mean','below_fraction_pollution_difference_mean']
    summary=primary[cols].copy();summary['below_fraction_pollution_difference_mean']*=100
    summary=summary.rename(columns=dict(zip(cols,['验证期','整体变化/%','>75变化/%','>115变化/%','>150变化/%','≤75变化/%','>75偏差变化','低估比例变化/百分点'])))
    summary['验证期']=summary['验证期'].map(qr.drawing.FOLD_LABELS)
    short=[f'本轮仅将tail改为固定低估平方惩罚3:1，复用q75轮保存的MSE基础分支及真实前缀门控。新增内层tail {done["new_inner_regressor_fits"]}次、外层tail {done["new_outer_regressor_fits"]}次，0新gate、0新GAN；其他数据、特征、路由及权重.25保持。','',selected+'。主对照仍固定原第100轮GAN，原尺度时序GAN为预指定次要臂。','',summary.round(2).to_markdown(index=False),'',
        '普通日成本、高值误差和偏差须同时判断。内层采用要求两年度所有guard通过，固定消融的外层表现不用于重新选择损失或GAN臂。','',
        '最高日2023-01-10观测231.2，全部三个固定seed的原GAN结果：','',peak.loc[peak.arm.eq('parent_epoch100')&peak.objective.isin(OBJECTIVES[:2]),['seed','objective','predicted_pm25','error']].round(2).to_markdown(index=False),'',
        '未增强3个seed槽共享同一seed42模型，每折每目标仅1独立fit；其他臂保留3固定seed，SD不是CI。>150日期仍仅3/2/7天，已测历史滚动更新属于当日估计，旧验证仍为探索性。']
    (REPORT/'简短汇报.md').write_text('\n'.join(short),encoding='utf-8')
    (REPORT/'完整结果.md').write_text('\n'.join(short+['','内层guard：','',guards.round(3).to_markdown(index=False),'',
        '108保存模型已独立重载，用同前缀工程输入复现预测、基础/门控/混合与540浓度段；完整逐seed及配对表另存CSV。只改变loss，3:1固定来自前一轮真实内层失败诊断，未用本轮外层找惩罚比例。']),encoding='utf-8')
    combined=combined_summary.loc[combined_summary.arm.eq('parent_epoch100')].copy();save('combined_parent100_primary_summary.csv',combined)
    combined_report=['两种偏高值目标均为预先固定对MSE的独立消融，未根据外层结果选q、惩罚或GAN臂。q75原报告原样保留。','',
        combined[['fold','objective','rmse_all_mean','rmse_pollution_mean','bias_pollution_mean','below_fraction_pollution_mean','rmse_gt115_mean','rmse_gt150_mean','rmse_clean_mean']].round(3).to_markdown(index=False),'',
        'q75训练内选择：'+'；'.join(qr.drawing.FOLD_LABELS[f]+': '+r['selected_objective'] for f,r in qfrozen['decisions'].items()),
        '3:1训练内选择：'+selected,'','偏差为估计减观测，线下率为估计低于观测的日期比例，不能当作门控概率或污染漏报率。最高日三seed仍应逐个判断，不宣布极值已解决。']
    (REPORT/'两轮综合简短汇报.md').write_text('\n'.join(combined_report),encoding='utf-8')
    (REPORT/'图注.md').write_text('\n\n'.join([
        '图1 原第100轮GAN/history26/原路由/.25合成权重下固定MSE、q75和不对称平方3:1：>75 RMSE（a）、平均偏差（b）、估计低于观测的日期比例（c）与≤75 RMSE（d）。3固定seed均值±样本SD；低估比例非污染漏报率，普通日成本单独展示。训练内拒绝的目标为固定消融，不能解释为采用。',
        '图2 主验证期同主方案的浓度区间RMSE（a）与偏差（b），n为日期数，偏差为估计减观测；3固定seed均值±样本SD。>150仅3天。两轮控制MSE数值完全一致，q75来源未修改。',
        '图3 主验证期原第100轮GAN固定seed42的MSE（a）、q75（b）与不对称平方3:1（c）真实观测-估计散点，所有面板共轴限、等比例，1:1黑虚线；>75为空心黑点，其余为浅灰实心。图内RMSE、偏差与低估日比例仅针对观测>75的33天，低估日比例为估计低于观测的日期比例。整体R²/RMSE保留完整CSV。标注训练内采用或固定消融，不按外层挑seed或损失。',
        '未增强3个seed槽共享同一42模型，每目标仅1独立fit，不作为3次重复证据。生成物化资格与样本未改变，回归损失目标变化并不提供新的完整化学机理验证。旧验证继续探索，无新盲测。']),encoding='utf-8')


def main():
    loaded=load_complete()
    if loaded is None:print(json.dumps({'status':'awaiting_complete','partial_results_published':False}));return
    metrics,bins,frozen,guards,done,pairings,qmetrics,qbins,qfrozen=loaded
    FIGURES.mkdir(parents=True,exist_ok=True)
    aggregate(metrics,pairings);changes=contrasts(metrics)
    predictions,peak,reload_audit=reload_predictions_and_bins(metrics,bins,frozen)
    combined,combined_bins,combined_summary,combined_changes=combined_data(metrics,bins,qmetrics,qbins)
    write_reports(changes,frozen,guards,done,peak,combined_summary,combined_changes,qfrozen)
    qr.drawing.style();figures=[('Fig01_三目标高值收益及普通日成本',figure_metrics(combined_summary)),
        ('Fig02_三目标主验证期浓度段',figure_bins(combined_bins)),('Fig03_三目标固定种子共同轴散点',figure_scatter(predictions,combined,frozen,qfrozen))]
    dimensions=[]
    for name,fig in figures:
        fig.savefig(FIGURES/(name+'.png'),dpi=600);fig.savefig(FIGURES/(name+'.svg'));dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM));plt.close(fig)
    HASHES[str(Path(__file__).resolve())]=sha(__file__);assert all(sha(p)==h for p,h in HASHES.items())
    audit=dict(status='passed',sources_sha256=HASHES,sources_unchanged=True,validation_rows=108,bin_rows=540,
        primary_arm='parent_epoch100',secondary_arm='raw_transition prespecified',fixed_underprediction_penalty=3.,
        no_outer_loss_or_GAN_arm_selection=True,paired_percentages_per_seed=True,q75_files_unchanged=True,
        same_MSE_control_exact_across_rounds=True,real_only_independent_fit_per_fold_objective=1,
        new_GAN_fits=0,reused_GAN_sets=18,new_inner_tail_fits=4,new_outer_tail_fits=done['new_outer_regressor_fits'],
        new_inner_gate_fits=0,new_outer_gate_fits=0,no_report_fitting=True,old_incumbents_replaced=False,
        no_old_test_scoring=True,reload_audit=reload_audit,figures=dimensions,raster_dpi=600,font_size_pt=7,pdf_written=False,
        scatter_statistic_population='observed_pm25>75',
        output_files_sha256={str(p):sha(p) for p in sorted(REPORT.rglob('*')) if p.is_file() and p.name!='report_integrity_audit.json'})
    (REPORT/'report_integrity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'complete','report':str(REPORT),'reloaded_models':108,'figures':3,'new_outer_tail_fits':done['new_outer_regressor_fits']},ensure_ascii=False))


if __name__=='__main__':main()
