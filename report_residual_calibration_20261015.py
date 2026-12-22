"""Completed-only read-only report for expanding chronological residual calibration."""
from pathlib import Path
import hashlib,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_quantile_tail_optimization as qr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/residual_calibration_20261015'
REPORT,FIGURES=OUT/'report',OUT/'report/figures'
FOLDS,SEEDS,ARMS=qr.FOLDS,qr.SEEDS,qr.ARMS
FIXED=('uncalibrated','scalar_expanding','process_ridge','process_ridge_physical')
OBJECTIVES=(*FIXED,'training_selected')
KEYS,GROUPS=('fold','seed','arm','objective'),('fold','arm','objective')
METRICS=qr.METRICS
LABELS={'uncalibrated':'原平方损失','scalar_expanding':'标量校正','process_ridge':'过程岭校正',
        'process_ridge_physical':'方向约束校正','training_selected':'训练内选定'}
MM,UNIT,HASHES=qr.MM,qr.UNIT,{}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_csv(path):
    path=Path(path);HASHES[str(path)]=sha(path)
    return pd.read_csv(path,float_precision='round_trip')
def read_json(path):
    path=Path(path);HASHES[str(path)]=sha(path)
    return json.loads(path.read_text(encoding='utf-8'))
def save(name,frame):frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def load_complete():
    marker=OUT/'experiment_complete.json'
    if not marker.exists():return None
    done=read_json(marker)
    if not done.get('completed'):return None
    metrics,bins=read_csv(OUT/'validation_metrics.csv'),read_csv(OUT/'concentration_bin_metrics.csv')
    frozen,protocol=read_json(OUT/'inner_selection_frozen.json'),read_json(OUT/'protocol_before_fitting.json')['protocol']
    inner,guards=read_csv(OUT/'inner_metrics.csv'),read_csv(OUT/'inner_comparisons.csv')
    manifest=read_json(OUT/'oof_manifest.json');source_audits=read_json(OUT/'calibration_source_audits.json')
    assert len(metrics)==done['prediction_rows']==180 and len(bins)==done['bin_rows']==900
    assert not metrics.duplicated(list(KEYS)).any() and not bins.duplicated([*KEYS,'bin_index']).any()
    assert set(metrics.fold)==set(FOLDS) and set(metrics.seed)==set(SEEDS)
    assert set(metrics.arm)==set(ARMS) and set(metrics.objective)==set(OBJECTIVES)
    assert metrics.groupby(list(GROUPS)).seed.nunique().eq(3).all()
    assert np.isfinite(metrics[list(METRICS)]).all().all()
    assert len(inner)==32 and len(guards)==18 and len(source_audits)==9
    assert sum(v['new_regressor_fits'] for v in manifest)==done['new_HGB_regressor_fits']==2
    assert sum(v['new_risk_gate_fits'] for v in manifest)==done['new_real_only_risk_gate_fits']==2
    assert done['inner_calibrator_fits']==24 and done['final_calibrator_fits']==9 and done['new_GAN_fits']==0
    assert not done['old_incumbents_replaced'] and done['no_test_scoring'] and done['only_chronological_inner_selection']
    assert protocol['original_p_uses_only_first26'] and protocol['no_outer_selection'] and protocol['old_GAN_qualification_unchanged']
    for fold in FOLDS:
        chosen=frozen['decisions'][fold]['selected']
        assert chosen in FIXED
        assert metrics.loc[metrics.fold.eq(fold)&metrics.objective.eq('training_selected')].selected.eq(chosen).all()
        for objective in FIXED:
            assert metrics.loc[metrics.fold.eq(fold)&metrics.objective.eq(objective)].selected.eq(objective).all()
    for row in manifest:
        assert pd.Timestamp(row['train_end'])<pd.Timestamp(row['holdout_start'])
    for row in source_audits:
        assert pd.Timestamp(row['source_end'])<=pd.Timestamp(protocol['folds'][row['fold']][0])
    pd.testing.assert_series_equal(bins.groupby(list(KEYS)).n.sum().sort_index(),metrics.set_index(list(KEYS)).n.sort_index(),check_names=False)
    return metrics,bins,frozen,protocol,inner,guards,done,manifest,source_audits


def summary_table(table,fields,groups=GROUPS):
    rows=[]
    for key,group in table.groupby(list(groups),sort=False):
        row=dict(zip(groups,key));row['seed_slots']=len(group)
        row['independent_original_models']=1 if row.get('arm')=='real_only' else len(group)
        chosen=row.get('objective')
        if chosen=='training_selected':
            chosen=group.selected.iloc[0] if 'selected' in group else read_json(OUT/'inner_selection_frozen.json')['decisions'][row['fold']]['selected']
        row['shared_calibrator_fits']=0 if chosen=='uncalibrated' else 1
        for field in fields:
            row[field+'_mean']=float(group[field].mean());row[field+'_sd']=float(group[field].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def contrasts(metrics):
    rows=[]
    for (fold,seed,arm),group in metrics.groupby(['fold','seed','arm'],sort=False):
        group=group.set_index('objective');old=group.loc['uncalibrated']
        for objective in OBJECTIVES[1:]:
            new=group.loc[objective];row=dict(fold=fold,seed=seed,arm=arm,objective=objective)
            for tag in ('all','pollution','gt115','gt150','clean'):
                row['rmse_'+tag+'_change_pct']=float((new['rmse_'+tag]/old['rmse_'+tag]-1)*100)
                row['bias_'+tag+'_difference']=float(new['bias_'+tag]-old['bias_'+tag])
            row['below_fraction_pollution_difference_pp']=float((new.below_fraction_pollution-old.below_fraction_pollution)*100)
            rows.append(row)
    per_seed=pd.DataFrame(rows)
    save('calibration_vs_same_arm_original_per_seed.csv',per_seed)
    fields=[c for c in per_seed.columns if c not in KEYS]
    summary=summary_table(per_seed,fields);save('calibration_vs_same_arm_original_mean_sd.csv',summary)
    arms=[]
    for (fold,seed,objective),group in metrics.groupby(['fold','seed','objective'],sort=False):
        group=group.set_index('arm');reference=group.loc['bootstrap']
        for arm in ('parent_epoch100','raw_transition'):
            current=group.loc[arm];row=dict(fold=fold,seed=seed,arm=arm,objective=objective)
            for tag in ('all','pollution','gt115','gt150','clean'):
                row['rmse_'+tag+'_change_pct']=float((current['rmse_'+tag]/reference['rmse_'+tag]-1)*100)
            arms.append(row)
    arms=pd.DataFrame(arms);save('GAN_vs_matched_bootstrap_per_seed.csv',arms)
    save('GAN_vs_matched_bootstrap_mean_sd.csv',summary_table(arms,[c for c in arms.columns if c not in KEYS]))
    return summary


def reload_models(metrics,bins,frozen,protocol):
    import run_quantile_tail_optimization as q  # sklearn before torch on this host.
    import residual_calibration_models as helper
    import joblib
    from threadpoolctl import threadpool_limits
    data=q.prev.load_data();assert data.date.max()<=pd.Timestamp('2023-08-31')
    data['NO2lag1']=data.NO2.shift(1);data['DIlag1']=data.DI.shift(1)
    predictions,observations,hashes,peaks,cap_rows={},{},{},[],[]
    max_pred=max_metric=max_bin=0.
    groups=bins.set_index(list(KEYS)).sort_index()
    with threadpool_limits(4):
        for record in metrics.itertuples(index=False):
            key=(record.fold,record.seed,record.arm,record.objective)
            folder=OUT/f'fold_{record.fold}'/f'seed_{record.seed}'/record.arm/record.objective
            frame=read_csv(folder/'predictions.csv')
            model_path=folder/'predictor.joblib';HASHES[str(model_path)]=sha(model_path)
            blob=joblib.load(model_path);model=blob['model']
            end,val_end,_=protocol['folds'][record.fold]
            val=data.loc[data.date.gt(end)&data.date.le(val_end)]
            assert frame.date.tolist()==val.date.dt.strftime('%Y-%m-%d').tolist()
            np.testing.assert_array_equal(frame.observed_pm25.to_numpy(),val.PM25.to_numpy())
            p=model.predict(val[blob['feature_names']].to_numpy(float))
            diff=float(np.max(abs(p-frame.predicted_pm25.to_numpy())));max_pred=max(max_pred,diff)
            np.testing.assert_allclose(p,frame.predicted_pm25,rtol=0,atol=1e-10)
            if isinstance(model,helper.CalibratedRegressor):
                detail=model.calibration_components(val[blob['feature_names']].to_numpy(float))
                original,risk=detail['original_prediction'],detail['calibration_risk_probability']
                raw,cap=detail['raw_correction'],model.calibrator.cap
                clipped=detail['clipped_correction'];hit=abs(raw)>cap+1e-10
                hashes[key]=(joblib.hash(model.original),joblib.hash(model.risk_gate),joblib.hash(model.calibrator))
            else:
                original=p;risk=frame.risk_probability.to_numpy(float)
                raw=clipped=np.zeros(len(p));cap=np.nan;hit=np.zeros(len(p),bool)
                hashes[key]=(joblib.hash(model),None,None)
            np.testing.assert_allclose(original,frame.original_prediction,rtol=0,atol=1e-10)
            np.testing.assert_allclose(risk,frame.risk_probability,rtol=0,atol=1e-10)
            np.testing.assert_allclose(p-original,frame.correction,rtol=0,atol=1e-10)
            y=frame.observed_pm25.to_numpy(float)
            expected=q.calibrated_metrics(y,p)
            for field in METRICS:
                delta=abs(getattr(record,field)-expected[field]);max_metric=max(max_metric,delta)
                np.testing.assert_allclose(getattr(record,field),expected[field],rtol=1e-12,atol=1e-10)
            for b,(lo,hi) in zip(groups.loc[key].sort_values('bin_index').itertuples(),[(-np.inf,35),(35,75),(75,115),(115,150),(150,np.inf)]):
                mask=(y>lo)&(y<=hi);error=(p-y)[mask];assert b.n==mask.sum()
                if len(error):
                    for field,value in [('rmse',np.sqrt(np.mean(error**2))),('bias',error.mean())]:
                        delta=abs(getattr(b,field)-value);max_bin=max(max_bin,delta)
                        np.testing.assert_allclose(getattr(b,field),value,rtol=1e-12,atol=1e-10)
                else:assert np.isnan(b.rmse) and np.isnan(b.bias)
            for tag,mask in [('all',np.ones(len(p),bool)),('clean',y<=75),('pollution',y>75),('gt115',y>115),('gt150',y>150)]:
                cap_rows.append(dict(zip(KEYS,key),population=tag,n=int(mask.sum()),cap=cap,
                    cap_hit_count=int(hit[mask].sum()),cap_hit_fraction=float(hit[mask].mean()),
                    mean_correction=float((p-original)[mask].mean()),mean_abs_correction=float(abs(p-original)[mask].mean()),
                    raw_correction_mean=float(raw[mask].mean()),clipped_correction_mean=float(clipped[mask].mean())))
            observations_frame=frame[['date','observed_pm25']]
            if record.fold in observations:pd.testing.assert_frame_equal(observations_frame,observations[record.fold],check_exact=True)
            else:observations[record.fold]=observations_frame
            predictions[key]=frame
            if record.fold=='main':
                row=frame.loc[frame.date.eq('2023-01-10')].iloc[0]
                peaks.append(dict(zip(KEYS,key),observed_pm25=row.observed_pm25,predicted_pm25=row.predicted_pm25,
                    original_prediction=row.original_prediction,correction=row.correction,risk_probability=row.risk_probability,
                    error=row.predicted_pm25-row.observed_pm25))
    risk_hashes,cal_hashes={},{}
    for key,frame in predictions.items():
        fold,seed,arm,objective=key
        original=predictions[(fold,seed,arm,'uncalibrated')]
        assert hashes[key][0]==hashes[(fold,seed,arm,'uncalibrated')][0]
        np.testing.assert_array_equal(frame.original_prediction,original.original_prediction)
        np.testing.assert_array_equal(frame.risk_probability,original.risk_probability)
        if hashes[key][1] is not None:
            if fold in risk_hashes:assert risk_hashes[fold]==hashes[key][1]
            else:risk_hashes[fold]=hashes[key][1]
            chosen=objective if objective!='training_selected' else frozen['decisions'][fold]['selected']
            ck=(fold,chosen)
            if ck in cal_hashes:assert cal_hashes[ck]==hashes[key][2]
            else:cal_hashes[ck]=hashes[key][2]
        if objective=='training_selected':pd.testing.assert_frame_equal(frame,predictions[(fold,seed,arm,frozen['decisions'][fold]['selected'])],check_exact=True)
        if arm=='real_only':pd.testing.assert_frame_equal(frame,predictions[(fold,42,arm,objective)],check_exact=True)
    caps=pd.DataFrame(cap_rows);peak=pd.DataFrame(peaks)
    save('cap_hits_and_corrections_per_seed.csv',caps);save('peak_20230110_all_seeds_and_arms.csv',peak)
    save('cap_hits_and_corrections_mean_sd.csv',summary_table(caps,['cap_hit_fraction','mean_correction','mean_abs_correction'],(*GROUPS,'population')))
    return predictions,peak,caps,dict(reloaded_models=180,verified_bins=900,maximum_prediction_difference=max_pred,
        maximum_metric_difference=max_metric,maximum_bin_difference=max_bin,original_model_hashes_exact=True,
        original_predictions_and_shared_risk_probabilities_exact=True,risk_gate_same_across_arms_and_seeds=True,
        cal_same_across_arms_and_seeds_per_fold_method=True,selected_predictions_follow_frozen_decisions=True,
        real_only_three_seed_slots_identical=True,
        observations_sha256={fold:hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest() for fold,frame in observations.items()})


def handles():
    return [Line2D([],[],color='black',marker=mark,linestyle=line,markersize=3,markerfacecolor='white',markeredgewidth=.5,lw=.65,label=LABELS[obj])
            for obj,mark,line in zip(FIXED,('o','s','^','D'),('-','--',':','-.'))]


def figure_scatter(predictions,metrics,frozen):
    frames=[predictions[('main',42,'parent_epoch100',o)] for o in FIXED]
    maximum=max(max(f.observed_pm25.max(),f.predicted_pm25.max()) for f in frames)
    limit=(0,max(250,np.ceil(maximum/25)*25))
    fig,axes=plt.subplots(2,2,figsize=(160*MM,145*MM))
    fig.subplots_adjust(left=.115,right=.97,bottom=.14,top=.975,wspace=.36,hspace=.36)
    for i,(ax,frame,obj) in enumerate(zip(axes.ravel(),frames,FIXED)):
        high=frame.observed_pm25.gt(75)
        ax.scatter(frame.loc[~high,'observed_pm25'],frame.loc[~high,'predicted_pm25'],s=4.,c='.65',alpha=.6,linewidths=0)
        ax.scatter(frame.loc[high,'observed_pm25'],frame.loc[high,'predicted_pm25'],s=9.,facecolors='none',edgecolors='black',linewidths=.5)
        ax.plot(limit,limit,color='black',ls='--',lw=.65);ax.set_xlim(limit);ax.set_ylim(limit);ax.set_aspect('equal',adjustable='box')
        ax.set_xlabel('观测PM₂.₅/('+UNIT+')',labelpad=3);ax.set_ylabel('估计PM₂.₅/('+UNIT+')',labelpad=3)
        ax.text(.035,.96,chr(97+i)+'.',transform=ax.transAxes,va='top')
        row=metrics.loc[metrics.fold.eq('main')&metrics.seed.eq(42)&metrics.arm.eq('parent_epoch100')&metrics.objective.eq(obj)].iloc[0]
        ax.text(.035,.86,f'>75 RMSE={row.rmse_pollution:.2f}\n偏差={row.bias_pollution:.2f}\n低估日比例={row.below_fraction_pollution:.1%}',transform=ax.transAxes,va='top',linespacing=1.35)
        adopted=frozen['decisions']['main']['selected']==obj
        label=LABELS[obj]+('（采用）' if adopted and obj!='uncalibrated' else '（消融）' if obj!='uncalibrated' else '')
        ax.text(.96,.04,label,transform=ax.transAxes,ha='right',va='bottom',fontsize=6.5);qr.drawing.open_axes(ax)
    fig.legend(handles=[Line2D([],[],color='.65',marker='o',markersize=2.,linestyle='none',label='观测≤75'),
        Line2D([],[],color='black',marker='o',markerfacecolor='white',markersize=3.,linestyle='none',label='观测>75'),
        Line2D([],[],color='black',ls='--',lw=.65,label='1:1')],loc='lower center',bbox_to_anchor=(.55,.012),ncol=3,columnspacing=1.5)
    save('main_seed42_four_scatter_data.csv',pd.concat([f.assign(objective=o) for f,o in zip(frames,FIXED)],ignore_index=True))
    return fig


def figure_metrics(summary):
    fig,axes=plt.subplots(2,2,figsize=(160*MM,140*MM))
    fig.subplots_adjust(left=.12,right=.985,bottom=.08,top=.97,wspace=.38,hspace=.35)
    fields=['rmse_all','rmse_pollution','bias_pollution','rmse_clean']
    labels=['整体RMSE','观测>75 RMSE','观测>75平均偏差','观测≤75 RMSE']
    for i,(ax,field,label) in enumerate(zip(axes.ravel(),fields,labels)):
        low,high=[],[]
        for j,obj in enumerate(FIXED):
            rows=summary.loc[summary.arm.eq('parent_epoch100')&summary.objective.eq(obj)].set_index('fold').loc[list(FOLDS)]
            mean,sd=rows[field+'_mean'].to_numpy(),rows[field+'_sd'].to_numpy()
            x=np.arange(3)+(j-1.5)*.05
            ax.errorbar(x,mean,yerr=sd,color='black',marker=('o','s','^','D')[j],ls=('-','--',':','-.')[j],markersize=3.,markerfacecolor='white',markeredgewidth=.5,lw=.65,elinewidth=.5,capsize=1.5)
            low.extend(mean-sd);high.extend(mean+sd)
        ax.set_xticks(np.arange(3),[qr.drawing.FOLD_LABELS[f] for f in FOLDS]);ax.set_xlim(-.3,2.3)
        ax.set_ylabel(label+'/('+UNIT+')',labelpad=3);ax.text(.025,.97,chr(97+i)+'.',transform=ax.transAxes,va='top');qr.drawing.open_axes(ax)
        if field.startswith('rmse'):ax.set_ylim(0,max(high)*1.2)
        else:ax.set_ylim(min(low)-5,max(5,max(high)+5));ax.axhline(0,color='black',lw=.5,ls='--')
        if i==0:ax.legend(handles=handles(),loc='lower left',bbox_to_anchor=(.025,.08),borderpad=0,handlelength=2.5,labelspacing=.35)
    return fig


def figure_bins(bins):
    data=bins.loc[bins.fold.eq('main')&bins.arm.eq('parent_epoch100')&bins.objective.isin(FIXED)]
    summary=data.groupby(['objective','bin_index']).agg(rmse_mean=('rmse','mean'),rmse_sd=('rmse','std'),bias_mean=('bias','mean'),bias_sd=('bias','std'),n=('n','first')).reset_index()
    save('main_parent100_bin_mean_sd.csv',summary)
    fig=plt.figure(figsize=(160*MM,159*MM));axes=[fig.add_axes([.10,.55,.87,.435]),fig.add_axes([.10,.075,.87,.43])]
    for i,(ax,field) in enumerate(zip(axes,['rmse','bias'])):
        values=[]
        for j,obj in enumerate(FIXED):
            rows=summary.loc[summary.objective.eq(obj)].sort_values('bin_index')
            valid=rows.n.gt(0)
            x=rows.loc[valid,'bin_index'].to_numpy()+(j-1.5)*.035
            mean,sd=rows.loc[valid,field+'_mean'].to_numpy(),rows.loc[valid,field+'_sd'].to_numpy()
            ax.errorbar(x,mean,yerr=sd,color='black',marker=('o','s','^','D')[j],ls=('-','--',':','-.')[j],markersize=3,markerfacecolor='white',markeredgewidth=.5,lw=.65,elinewidth=.5,capsize=1.5)
            values.extend(mean-sd);values.extend(mean+sd)
        ax.set_xticks(np.arange(5),['≤35','(35,75]','(75,115]','(115,150]','>150']);ax.set_xlim(-.25,4.25)
        ax.set_xlabel('观测PM₂.₅区间/('+UNIT+')',labelpad=3);ax.set_ylabel(('RMSE' if i==0 else '平均偏差')+'/('+UNIT+')',labelpad=3)
        ax.text(.025,.975,chr(97+i)+'.',transform=ax.transAxes,va='top');qr.drawing.open_axes(ax)
        if i==0:
            ax.set_ylim(0,max(values)*1.19)
            for x,n in enumerate(summary.loc[summary.objective.eq('uncalibrated')].n):ax.text(x,.94,f'$n$={n}',transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=6.5)
            ax.legend(handles=handles(),loc='upper left',bbox_to_anchor=(.025,.80),borderpad=0,handlelength=2.4,labelspacing=.35)
        else:ax.set_ylim(np.floor(min(values)/25)*25-5,max(15,np.ceil(max(values)/10)*10+5));ax.axhline(0,color='black',lw=.5,ls='--')
    return fig


def write_report(changes,frozen,guards,done,peak,caps,source_audits):
    repair=read_json(OUT/'implementation_repair.json')
    assert repair['scientific_protocol_unchanged'] and repair['model_hyperparameters_unchanged']
    assert repair['outer_predictions_before_second_repair']==0
    primary=changes.loc[changes.arm.eq('parent_epoch100')].copy();save('primary_parent100_changes_mean_sd.csv',primary)
    columns=['fold','objective','rmse_all_change_pct_mean','rmse_pollution_change_pct_mean','rmse_gt115_change_pct_mean','rmse_gt150_change_pct_mean','rmse_clean_change_pct_mean','bias_pollution_difference_mean','below_fraction_pollution_difference_pp_mean']
    display=primary[columns].copy();display['fold']=display.fold.map(qr.drawing.FOLD_LABELS);display['objective']=display.objective.map(LABELS)
    display.columns=['验证期','方法','整体变化/%','>75变化/%','>115变化/%','>150变化/%','≤75变化/%','高值偏差变化','低估日比例变化/百分点']
    selected='；'.join(qr.drawing.FOLD_LABELS[f]+'：'+LABELS[r['selected']] for f,r in frozen['decisions'].items())
    audit_table=pd.DataFrame(source_audits);save('final_calibration_source_audits.csv',audit_table)
    capdisplay=summary_table(caps.loc[caps.arm.eq('parent_epoch100')&caps.objective.isin(FIXED)&caps.population.eq('pollution')],['cap_hit_fraction','mean_abs_correction'])
    short=[f'本轮在冻结原模型后，增加标量、过程岭和方向约束三种残差校正。2017年起真实按年前缀预测构成OOF；每个内层年仅用更早年份估计校正系数、均值/标准差及cap。新增HGB {done["new_HGB_regressor_fits"]}个、真实风险gate {done["new_real_only_risk_gate_fits"]}个；内层校正{done["inner_calibrator_fits"]}次、最终校正{done["final_calibrator_fits"]}次，0新GAN。',
        '', '审计记录写入修复前另有2次标量解析计算尝试，最终保存33个独立校正器；实际代码快照为code_snapshot_repaired_v2。修复未改数学、超参数或科学协议，修复前未产生外层预测。',
        '', '训练内选择：'+selected+'。其他固定方法保留消融，外层不重选损失、种子或GAN臂。', '', display.round(2).to_markdown(index=False),'',
        '过程量为前日PM与原估计差、前日PM变化、NO₂变化和log(DI+1)变化，新增NO₂/DI前日两列；旧预测模型及风险gate仍只读原26列。方向约束只规定固定风险下的校正系数符号，不代表端到端单调或完整化学守恒。', '',
        '主验证期最高日2023-01-10观测231.2，原方向GAN全部固定种子：','',peak.loc[peak.arm.eq('parent_epoch100')&peak.objective.isin(FIXED),['seed','objective','predicted_pm25','correction','error']].round(2).to_markdown(index=False),'',
        '观测>75组的cap触发比例及平均绝对校正（3个seed槽均值±样本SD）：','',capdisplay[['fold','objective','cap_hit_fraction_mean','cap_hit_fraction_sd','mean_abs_correction_mean']].round(3).to_markdown(index=False),'',
        '未增强3个seed槽共享同一原模型及校正器，每折每方法仅1独立模型；其他臂3seed也共用同一真实OOF校正器，SD反映既有增强/回归种子差异。>150仅3/2/7天。历史输入按已测前日及更早观测滚动更新，本轮仍为旧验证上的探索性比较，无新盲测。']
    (REPORT/'简短汇报.md').write_text('\n'.join(short),encoding='utf-8')
    (REPORT/'完整结果.md').write_text('\n'.join(short+['','内层逐年度guard：','',guards.round(4).to_markdown(index=False),'',
        '180保存模型已重载并复现900浓度段。原模型对象hash、原估计、真实风险gate及其概率保持，训练内选定分支严格跟随冻结决定。所有源文件hash留存。']),encoding='utf-8')
    (REPORT/'图注.md').write_text('\n\n'.join([
        '图1 主验证期原第100轮GAN固定seed42的原平方损失、标量、过程岭与方向约束校正真实散点。共用等比例轴与1:1虚线，灰点≤75、空心黑点>75；图内RMSE/偏差/低估日比例仅针对观测>75的33天。低估日比例不是污染漏报率。未在双年度训练内通过的方法为固定消融。整体指标另存CSV。',
        '图2 原第100轮GAN三验证折的整体、高值、普通日RMSE和高值偏差，4种固定方法均值±样本SD。各方法来自同折共用真实OOF校正器；3seed不是3次校正器重拟合，SD不是CI。',
        '图3 主验证期原第100轮GAN各观测浓度区间RMSE及偏差（估计减观测）。区间用于误差诊断，n为日期数，空区间不绘制；>150仅3天。',
        '所有方案保留原物化资格及既有合成样本权重，新增方向约束只作用于残差线性系数。未增强每方法只有1独立模型；采用由此前真实年度guard决定，外层图表不用于重新选方案。']),encoding='utf-8')


def main():
    loaded=load_complete()
    if loaded is None:print(json.dumps(dict(status='awaiting_complete',partial_results_published=False)));return
    metrics,bins,frozen,protocol,inner,guards,done,manifest,source_audits=loaded
    FIGURES.mkdir(parents=True,exist_ok=True)
    save('validation_per_seed.csv',metrics);summary=summary_table(metrics,METRICS);save('all_three_seed_slots_mean_sd.csv',summary)
    changes=contrasts(metrics)
    predictions,peak,caps,reload_audit=reload_models(metrics,bins,frozen,protocol)
    write_report(changes,frozen,guards,done,peak,caps,source_audits)
    qr.drawing.style();figures=[('Fig01_四校正方法共同轴散点',figure_scatter(predictions,metrics,frozen)),
        ('Fig02_高值收益与普通日成本',figure_metrics(summary)),('Fig03_主验证期浓度段误差',figure_bins(bins))]
    dimensions=[]
    for name,fig in figures:
        fig.savefig(FIGURES/(name+'.png'),dpi=600);fig.savefig(FIGURES/(name+'.svg'))
        dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM));plt.close(fig)
    HASHES[str(Path(__file__).resolve())]=sha(__file__)
    assert all(sha(p)==h for p,h in HASHES.items())
    audit=dict(status='passed',sources_sha256=HASHES,sources_unchanged=True,validation_rows=180,bin_rows=900,
        inner_prediction_configurations=32,inner_calibrator_fits=24,final_calibrator_fits=9,new_HGB_fits=2,new_risk_gate_fits=2,new_GAN_fits=0,
        saved_unique_calibrators=33,extra_scalar_computation_attempts_before_record_repairs=2,total_calibration_computation_attempts=35,
        actual_training_code_snapshot='code_snapshot_repaired_v2',record_repairs_preserved_math_hyperparameters_and_protocol=True,
        no_report_fitting=True,only_earlier_OOF_calibration=True,outer_never_selects=True,old_incumbents_replaced=False,
        parent_epoch100_primary=True,raw_transition_prespecified_secondary=True,paired_percentages_per_seed=True,
        real_only_independent_model_per_fold_method=1,shared_real_calibrator_per_fold_method=True,
        conditional_coefficient_direction_not_end_to_end_monotonicity=True,no_old_test_scoring=True,
        reload_audit=reload_audit,figures=dimensions,raster_dpi=600,font_size_pt=7,pdf_written=False,
        output_sha256={str(p):sha(p) for p in REPORT.rglob('*') if p.is_file() and p.name!='report_integrity_audit.json'})
    (REPORT/'report_integrity_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='complete',report=str(REPORT),reloaded_models=180,figures=3),ensure_ascii=False))


if __name__=='__main__':main()
