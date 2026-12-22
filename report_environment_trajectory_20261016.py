"""Zero-fit saved-CSV report of the fixed downstream environmental histories.

--run requires completed training, independent audit and all54 event intervals.
Metrics are recomputed independently of the runner. No model loading or choice.
"""
from pathlib import Path
import argparse
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import report_rise_capacity_factorial_20261016 as independent

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/environment_trajectory_20261016'
REPORT=OUT/'report'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
FOLDS=('main','historical_2020','historical_2021')
ARMS=('real_only','bootstrap','parent_epoch100')
SEEDS=(42,2026,3407)
CELLS=('baseline','stats_rise','stats_phase','stats_both','raw_rise','raw_phase','raw_both')
NEW=CELLS[1:]
ENCODINGS=('stats','raw')
HEADS=('rise','phase')
KEYS=['fold','seed','arm','mode']
RAW17=['MDA8','NO2','BLH','RH','SLP','SSR','T2m','TCC','U10','V10',
    'U100','V100','U500','V500','U850','V850','TP']
LABEL=dict(baseline='基线38',stats_rise='统计·升',stats_phase='统计·相',stats_both='统计·双',
    raw_rise='原始·升',raw_phase='原始·相',raw_both='原始·双')
ALABEL=dict(real_only='真实数据',bootstrap='配额重采样',parent_epoch100='物化约束GAN')
FLABEL=dict(main='主期',historical_2020='2020期',historical_2021='2021期')
PHASE_METRICS=('brier_natural','logloss_natural','auc_natural','accuracy_threshold_0p5',
    'mean_probability_all_rise','mean_probability_all_nonrise','mean_probability_high_rise','mean_probability_high_nonrise')
METRICS=tuple(dict.fromkeys((*independent.METRICS,'mae_high','below_fraction_high','bias_clean',
    'below_fraction_high_rise','below_fraction_high_fall',*PHASE_METRICS)))
FROZEN=('observed_pm25','observed_lag1','reference_rise_probability','raw_nonrise_magnitude',
    'nonrise_magnitude','nonrise_floor_applied','nonrise_upper_applied','base_prediction',
    'gate_probability','mixing_fraction','original_prediction')
HASHES={}
error=independent.error
array_sha=independent.array_sha


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def track(path):
    path=Path(path).resolve()
    assert path.name!='supplied_data.csv' and path.suffix.lower()!='.xlsx'
    s=sha(path);assert str(path) not in HASHES or HASHES[str(path)]==s
    HASHES[str(path)]=s
    return path
def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8-sig'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def save(name,frame):frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def phase_metrics(frame):
    y=frame.observed_pm25.to_numpy(float);lag=frame.observed_lag1.to_numpy(float)
    truth=y>lag;p=frame.rise_probability.to_numpy(float);pred=p>=.5
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and truth.any() and (~truth).any()
    pp=p[truth];pn=p[~truth]
    auc=float(((pp[:,None]>pn[None,:]).sum()+.5*(pp[:,None]==pn[None,:]).sum())/(len(pp)*len(pn)))
    eps=np.finfo(np.float64).eps;safe=np.clip(p,eps,1-eps)
    result=dict(n=len(y),n_rise=int(truth.sum()),brier_natural=float(np.mean((p-truth)**2)),
        logloss_natural=float(-np.mean(truth*np.log(safe)+(~truth)*np.log1p(-safe))),auc_natural=auc,
        accuracy_threshold_0p5=float((pred==truth).mean()),
        true_positive=int((pred&truth).sum()),false_positive=int((pred&~truth).sum()),
        true_negative=int((~pred&~truth).sum()),false_negative=int((~pred&truth).sum()))
    for name,mask in [('all_rise',truth),('all_nonrise',~truth),('high_rise',(y>75)&truth),('high_nonrise',(y>75)&~truth)]:
        result['n_'+name]=int(mask.sum());result['mean_probability_'+name]=float(p[mask].mean()) if mask.any() else np.nan
    return result


def verify_formula(frame):
    lag=frame.observed_lag1.to_numpy(float);raw=frame.raw_rise_magnitude.to_numpy(float)
    up=np.maximum(0,raw);p=frame.rise_probability.to_numpy(float)
    down=np.clip(frame.raw_nonrise_magnitude.to_numpy(float),0,lag)
    before=lag+p*up-(1-p)*down;tail=np.maximum(0,before)
    prediction=frame.base_prediction.to_numpy(float)+frame.mixing_fraction.to_numpy(float)*(tail-frame.base_prediction.to_numpy(float))
    maximum=0.
    for field,value in [('rise_magnitude',up),('nonrise_magnitude',down),('phase_weight_used',p),
        ('tail_prediction',tail),('phase_tail_prediction',tail),('predicted_pm25',prediction),
        ('predicted_tail_increment',tail-lag),('phase_predicted_increment',tail-lag),
        ('raw_tail_prediction',lag+p*raw-(1-p)*frame.raw_nonrise_magnitude.to_numpy(float)),
        ('phase_q75_prediction',prediction)]:maximum=max(maximum,error(frame[field],value))
    np.testing.assert_array_equal(frame.phase_class_prediction.to_numpy(bool),p>=.5)
    np.testing.assert_array_equal(frame.rise_floor_applied.to_numpy(bool),raw<0)
    np.testing.assert_array_equal(frame.phase_tail_floor_applied.to_numpy(bool),before<0)
    return maximum


def encode(x,h,encoding):
    assert x.shape[1]==38 and h.shape==(len(x),7,17)
    # Definition-only rebuild. NPZ reload can change the history memory layout
    # and last-bit reduction order; direct fitted-array hashes remain exact.
    means=h[:,-3:,:].mean(axis=1)
    extra=h.reshape(len(x),119) if encoding=='raw' else np.column_stack([
        means[:,:16],np.einsum('ntv,t->nv',h,np.arange(-3.,4.))/28.])
    return np.column_stack([x,extra])


def expected_names(base,encoding):
    assert len(base)==38 and base[:17]==RAW17
    extra=[f'{v}_environment_lag{lag}' for lag in range(7,0,-1) for v in RAW17] if encoding=='raw' else [
        *[f'{v}_environment_past_mean3' for v in RAW17 if v!='TP'],*[f'{v}_environment_past_slope7' for v in RAW17]]
    return base+extra


def audit_fit_arrays(fits,protocol):
    rows=[];cache={}
    base_names=list(js(SOURCE/'fold_main/seed_42/real_only/fitted_rises/training_audit.json')['feature_names'])+[
        'PM25_change1','PM25_change_mean3','DI_lag1','log_DI_ratio1','NO2_lag1','NO2_change1',
        'RI_change1','BLH_change1','RH_change1','TP_past_sum3','doy_sin','doy_cos']
    assert base_names[:17]==protocol['raw_environment_names']==RAW17
    for fit in fits.itertuples(index=False):
        path=track(fit.model_path);folder=path.parent
        if folder not in cache:
            common=js(folder/'training_audit.json');source=track(folder/'source_fit_arrays.npz')
            assert sha(source)==common['source_npz_sha256']==sha(track(common['source_npz_path']))
            with np.load(source,allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
            assert {k:array_sha(v) for k,v in a.items()}==common['full_array_sha256']
            np.testing.assert_array_equal(a['full_delta'],a['full_y']-a['full_x38'][:,20])
            np.testing.assert_array_equal(a['rise_mask'],a['full_delta']>0)
            with np.load(track(folder/'trajectory_arrays.npz'),allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
            np.testing.assert_array_equal(t['context_id'],a['context_id'])
            assert array_sha(t['history7_raw17'])==common['history_sha256']
            encoding_max=0.
            for e in ENCODINGS:
                np.testing.assert_array_equal(t['full_x_'+e][:,:38],a['full_x38'])
                encoding_max=max(encoding_max,error(t['full_x_'+e],encode(a['full_x38'],t['history7_raw17'],e)))
                assert array_sha(t['full_x_'+e])==common['encoded_sha256'][e]
            common['independent_encoding_max_abs_difference']=encoding_max
            cache[folder]=(common,a,t)
        common,a,t=cache[folder];e=fit.encoding;role=fit.role
        audit=js(folder/f'{e}_{role}_fit_audit.json');mask=a['rise_mask'];full=t['full_x_'+e]
        x=full[mask] if role=='rise' else full
        y=a['full_delta'][mask] if role=='rise' else mask.astype(int)
        w=a['changed_full_weights'][mask] if role=='rise' else a['original_full_weights']
        assert audit['fit_X_sha256']==array_sha(x) and audit['fit_y_sha256']==array_sha(y)
        assert audit['fit_weight_sha256']==array_sha(w) and audit['frozen_hashes']==common['frozen_hashes']
        assert audit['feature_names']==expected_names(base_names,e)
        params=dict(protocol['rise_parameters' if role=='rise' else 'phase_parameters'],random_state=fit.fit_seed)
        assert audit['parameters']==params and audit['role']==role and audit['encoding']==e
        rows.append(dict(role=role,encoding=e,mode=fit.mode,fit_seed=fit.fit_seed,n_rows=len(y),n_columns=x.shape[1],
            n_real=common['n_real'],n_generated=common['n_generated'],weight_source='changed positive subset' if role=='rise' else 'original all rows',
            fit_X_sha256=array_sha(x),fit_y_sha256=array_sha(y),fit_weight_sha256=array_sha(w),
            history_sha256=common['history_sha256'],independent_encoding_max_abs_difference=common['independent_encoding_max_abs_difference'],
            model_path=str(path)))
    assert len(rows)==84 and len(cache)==21
    assert fits.groupby(['encoding','role']).size().to_dict()=={(e,r):21 for e in ENCODINGS for r in HEADS}
    return pd.DataFrame(rows)


def thresholds():
    values={};rows=[]
    for fold in FOLDS:
        folder=SOURCE/f'fold_{fold}/seed_42/real_only/fitted_rises';audit=js(folder/'training_audit.json')
        with np.load(track(folder/'density_y_delta_q75_fit_arrays.npz'),allow_pickle=False) as a:d=a['full_delta'][:audit['n_real']]
        value=float(np.quantile(d[d>0],.9,method='linear'));values[fold]=value
        rows.append(dict(fold=fold,positive_delta_q90=value,source='real eligible training only'))
    return values,pd.DataFrame(rows)


def comparisons(metrics):
    baseline=[];effects=[];arms=[]
    for (fold,seed,arm),group in metrics.groupby(['fold','seed','arm'],sort=False):
        t=group.set_index('mode')
        for mode in NEW:
            baseline.append(dict(fold=fold,seed=seed,arm=arm,mode=mode,reference='baseline',
                **{'difference_'+m:float(t.loc[mode,m]-t.loc['baseline',m]) for m in METRICS}))
        for e in ENCODINGS:
            definitions=[('rise_effect_original_phase',e+'_rise','baseline'),('rise_effect_new_phase',e+'_both',e+'_phase'),
                ('phase_effect_original_rise',e+'_phase','baseline'),('phase_effect_new_rise',e+'_both',e+'_rise')]
            for effect,new,reference in definitions:
                effects.append(dict(fold=fold,seed=seed,arm=arm,encoding=e,effect=effect,new=new,reference=reference,
                    **{'difference_'+m:float(t.loc[new,m]-t.loc[reference,m]) for m in METRICS}))
            effects.append(dict(fold=fold,seed=seed,arm=arm,encoding=e,effect='rise_by_phase_interaction',
                new=e+'_both-'+e+'_rise',reference=e+'_phase-baseline',
                **{'difference_'+m:float(t.loc[e+'_both',m]-t.loc[e+'_rise',m]-t.loc[e+'_phase',m]+t.loc['baseline',m]) for m in METRICS}))
    for (fold,seed,mode),group in metrics.groupby(['fold','seed','mode'],sort=False):
        t=group.set_index('arm')
        for reference in ('real_only','bootstrap'):
            arms.append(dict(fold=fold,seed=seed,mode=mode,arm='parent_epoch100',reference_arm=reference,
                **{'difference_'+m:float(t.loc['parent_epoch100',m]-t.loc[reference,m]) for m in METRICS}))
    return pd.DataFrame(baseline),pd.DataFrame(effects),pd.DataFrame(arms)


def audit_intervals(metrics):
    assert js(OUT/'event_audit/integrity_audit.json')['verified']
    table=csv(OUT/'event_audit/all54_event_intervals.csv')
    assert len(table)==54 and set(table.method)==set(NEW) and table.reference.eq('baseline').all()
    assert not table.duplicated(['fold','arm','method']).any()
    for r in table.itertuples(index=False):
        t=metrics[metrics.fold.eq(r.fold)&metrics.arm.eq(r.arm)].pivot(index='seed',columns='mode',values='rmse_high')
        error(float((t[r.method]-t['baseline']).mean()),r.difference_high_rmse)
        assert r.conditional_95pct_lower<=r.conditional_95pct_upper
    return table


def calibration_rows(frame,key):
    score=frame.rise_probability.to_numpy(float);truth=(frame.observed_pm25>frame.observed_lag1).to_numpy(int)
    bins=np.minimum((score*10).astype(int),9);rows=[]
    for b in range(10):
        mask=bins==b;rows.append(dict(zip(KEYS,key),bin=b,lower=b/10,upper=(b+1)/10,n=int(mask.sum()),
            mean_score=float(score[mask].mean()) if mask.any() else np.nan,
            observed_rise_fraction=float(truth[mask].mean()) if mask.any() else np.nan))
    return rows


def figures(frames,summary):
    independent.style();folder=REPORT/'figures';folder.mkdir();mm=1/25.4;artifacts=[];plot_rows=[]
    base=frames['main',42,'parent_epoch100','baseline'];dates=pd.to_datetime(base.date)
    mask=dates.between('2023-01-05','2023-01-15');assert int(mask.sum())==11
    fig,axes=plt.subplots(1,2,figsize=(160*mm,90*mm),sharey=True)
    fig.subplots_adjust(left=.1,right=.985,bottom=.19,top=.80,wspace=.14)
    colors=['#666666','#D55E00','#0072B2','#009E73'];marks=['s','^','D','v'];styles=['--','-','-.',':']
    for ax,e,title in zip(axes,ENCODINGS,['(a) 统计轨迹71列','(b) 原始轨迹157列']):
        ax.plot(dates[mask],base.observed_pm25.to_numpy(float)[mask],color='black',marker='o',ms=2.3,lw=1.05,label='观测')
        for mode,color,mark,ls,label in zip(['baseline',e+'_rise',e+'_phase',e+'_both'],colors,marks,styles,['基线38','上升头','相位头','双头']):
            values=np.stack([frames['main',s,'parent_epoch100',mode].predicted_pm25.to_numpy(float) for s in SEEDS]);mean=values.mean(0)
            ax.plot(dates[mask],mean[mask],color=color,marker=mark,ms=2.0,lw=.85,ls=ls,label=label)
            for i in np.flatnonzero(mask):plot_rows.append(dict(figure='Fig01',encoding=e,mode=mode,date=str(dates.iloc[i].date()),
                observed=float(base.observed_pm25.iloc[i]),display_seed_mean=float(mean[i]),minimum=float(values[:,i].min()),maximum=float(values[:,i].max())))
        independent.axes_style(ax);ax.set_title(title,pad=5);ax.set_ylim(0,250);ax.set_xlabel('日期（2023年）')
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel('PM₂.₅/(μg·m⁻³)')
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.54,.99),ncol=5,columnspacing=1.)
    for ext in ('png','svg'):
        p=folder/f'Fig01_主期GAN两种轨迹峰值过程.{ext}';fig.savefig(p,dpi=600);artifacts.append(p)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(160*mm,110*mm),sharey=True)
    fig.subplots_adjust(left=.15,right=.985,bottom=.16,top=.92,wspace=.16,hspace=.25)
    arm_color={'real_only':'#4A4A4A','bootstrap':'#0072B2','parent_epoch100':'#D55E00'};arm_mark={'real_only':'o','bootstrap':'s','parent_epoch100':'^'}
    for ri,metric in enumerate(('rmse_high','rmse_clean')):
        v=summary[metric+'_mean'];sd=summary[metric+'_sd'];lo=max(0,float((v-sd).min())-.7);hi=float((v+sd).max())+.7
        for ci,fold in enumerate(FOLDS):
            ax=axes[ri,ci]
            for ai,arm in enumerate(ARMS):
                part=summary[summary.fold.eq(fold)&summary.arm.eq(arm)].set_index('mode').loc[list(CELLS)]
                ax.errorbar(part[metric+'_mean'],np.arange(7)+(ai-1)*.18,xerr=part[metric+'_sd'],
                    fmt=arm_mark[arm],color=arm_color[arm],ms=2.3,lw=.5,capsize=1.2)
            ax.set_yticks(np.arange(7),[LABEL[m] for m in CELLS]);ax.set_ylim(6.5,-.5);ax.set_xlim(lo,hi)
            ax.xaxis.set_major_locator(MaxNLocator(3));independent.axes_style(ax)
            if ri==0:ax.set_title(FLABEL[fold])
            if ci==0:ax.set_ylabel('高值日' if ri==0 else '普通日',labelpad=7)
            if ri==1:ax.set_xlabel('RMSE/(μg·m⁻³)')
    handles=[Line2D([],[],color=arm_color[a],marker=arm_mark[a],ls='none',ms=3,label=ALABEL[a]) for a in ARMS]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.56,.015),ncol=3)
    for ext in ('png','svg'):
        p=folder/f'Fig02_全部三期数据臂七组误差.{ext}';fig.savefig(p,dpi=600);artifacts.append(p)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(180*mm,70*mm),sharex=True,sharey=True)
    fig.subplots_adjust(left=.075,right=.99,bottom=.25,top=.84,wspace=.25)
    high=base.observed_pm25.to_numpy(float)>75;assert int(high.sum())==33
    y=base.observed_pm25.to_numpy(float)[high];scatter_rows=[]
    for ax,mode,title in zip(axes,['baseline','stats_both','raw_both'],['(a) 基线38','(b) 统计·双头','(c) 原始·双头']):
        p=np.stack([frames['main',s,'parent_epoch100',mode].predicted_pm25.to_numpy(float) for s in SEEDS]).mean(0)[high]
        residual=p-y;rmse=float(np.sqrt(np.mean(residual**2)));bias=float(residual.mean());below=float((p<y).mean());above=float((p>y).mean())
        ax.plot([0,250],[0,250],ls='--',color='black',lw=.75)
        ax.scatter(y,p,s=12,facecolor='#0072B2',edgecolor='white',linewidth=.25,alpha=.75,zorder=3)
        ax.set_xlim(0,250);ax.set_ylim(0,250);ax.set_aspect('equal',adjustable='box');ax.set_xticks([0,125,250]);ax.set_yticks([0,125,250])
        ax.text(.04,.96,f'均值点 RMSE={rmse:.1f}\nBias={bias:.1f}\n低估/高估={below:.0%}/{above:.0%}',transform=ax.transAxes,va='top',fontsize=6)
        ax.set_title(title,pad=4);ax.set_xlabel('观测/(μg·m⁻³)');independent.axes_style(ax)
        for j,i in enumerate(np.flatnonzero(high)):scatter_rows.append(dict(mode=mode,date=str(dates.iloc[i].date()),
            observed=float(y[j]),display_seed_mean=float(p[j]),display_point_rmse=rmse,display_point_bias=bias,
            display_below_fraction=below,display_above_fraction=above,independent_seed_metrics=False))
    axes[0].set_ylabel('预测/(μg·m⁻³)')
    for ext in ('png','svg'):
        p=folder/f'Fig03_主期GAN固定三组高值1比1散点.{ext}';fig.savefig(p,dpi=600);artifacts.append(p)
    plt.close(fig)
    save('figure_peak_display_values.csv',pd.DataFrame(plot_rows));save('figure_scatter_display_values.csv',pd.DataFrame(scatter_rows))
    return artifacts


def text_report(summary,intervals):
    main=summary[summary.fold.eq('main')&summary.arm.eq('parent_epoch100')].set_index('mode');rows=[]
    h21=summary[summary.fold.eq('historical_2021')&summary.arm.eq('parent_epoch100')].set_index('mode')
    lead=f'固定的统计相位头对照在主期GAN高值RMSE为{main.loc["stats_phase","rmse_high_mean"]:.2f}（基线{main.loc["baseline","rmse_high_mean"]:.2f}），2021期为{h21.loc["stats_phase","rmse_high_mean"]:.2f}（基线{h21.loc["baseline","rmse_high_mean"]:.2f}），跨期方向相反。主期该设置峰日仅预测{main.loc["stats_phase","peak_prediction_mean"]:.2f}，实际231.2 μg·m⁻³，最高预测仍晚{main.loc["stats_phase","global_peak_date_offset_days_mean"]:.0f}天，高值峰尚未解决。'
    train_dir=ROOT/'diagnostics/environment_trajectory_result_review_20261016/training_only'
    train_audit=js(train_dir/'integrity_audit.json');assert train_audit['verified'] and train_audit['new_fits']==0
    train=csv(train_dir/'all27_training_group_seed_means.csv');support=[]
    for fold in FOLDS:
        for mode in ('baseline','stats_rise','raw_rise'):
            part=train[train.fold.eq(fold)&train['mode'].eq(mode)].set_index('group')
            val=summary[summary.fold.eq(fold)&summary.arm.eq('parent_epoch100')&summary['mode'].eq(mode)].iloc[0]
            support.append(dict(fold=fold,mode=mode,training_extreme_delta_gt100_real_rows=int(part.loc['extreme_delta_gt100','n_real_group']),
                training_extreme_delta_gt100_up_rmse=float(part.loc['extreme_delta_gt100','rmse']),
                training_high_rise_up_rmse=float(part.loc['high_rise','rmse']),validation_high_rise_final_rmse=float(val.rmse_high_rise_mean)))
    save('training_generalization_context.csv',pd.DataFrame(support))
    for mode in CELLS:
        r=main.loc[mode];rows.append({'设置':LABEL[mode],'高值RMSE':f'{r.rmse_high_mean:.2f}±{r.rmse_high_sd:.2f}',
            '高值Bias':f'{r.bias_high_mean:.2f}','普通日RMSE':f'{r.rmse_clean_mean:.2f}','误报数':f'{r.false_alarm_count_mean:.2f}',
            '观测峰日预测':f'{r.peak_prediction_mean:.2f}','全期最高日偏移/d':f'{r.global_peak_date_offset_days_mean:.1f}',
            '相位Brier':f'{r.brier_natural_mean:.3f}'})
    all_rows=[]
    for fold in FOLDS:
        for arm in ARMS:
            for mode in CELLS:
                r=summary[summary.fold.eq(fold)&summary.arm.eq(arm)&summary['mode'].eq(mode)].iloc[0]
                all_rows.append({'时期':FLABEL[fold],'数据臂':ALABEL[arm],'设置':LABEL[mode],
                    '高值RMSE':f'{r.rmse_high_mean:.2f}±{r.rmse_high_sd:.2f}',
                    '普通日RMSE':f'{r.rmse_clean_mean:.2f}±{r.rmse_clean_sd:.2f}',
                    '高值Bias':f'{r.bias_high_mean:.2f}','峰日预测':f'{r.peak_prediction_mean:.2f}'})
    ev=intervals.copy();ev['时期']=ev.fold.map(FLABEL);ev['数据臂']=ev.arm.map(ALABEL);ev['设置−基线']=ev.method.map(LABEL)
    ev['高值RMSE差']=ev.difference_high_rmse.map(lambda x:f'{x:.3f}')
    ev['条件事件95%区间']=ev.apply(lambda r:f'[{r.conditional_95pct_lower:.3f}, {r.conditional_95pct_upper:.3f}]',axis=1)
    body=[lead,'新增环境历史只进入相应上升头/相位头：统计71列、原始157列；基线与6个预定对照全部保留。84次新头拟合，没有新RNN、GAN或样本，没有方法/种子选择。',
        '主期GAN：下表按各seed先算指标，再取均值；观测最高浓度为231.2 μg·m⁻³。相位分数提高不等于浓度准确，需同时看高值Bias、RMSE、峰日预测与滞后。',
        independent.md_table(pd.DataFrame(rows),list(rows[0])),
        '图1曲线和图3散点采用三seed预测均值，只用于展示；未将该均值作为新集成模型评价。图3固定33个高值日、基线/统计双头/原始双头，等比例0–250轴。其面板RMSE/Bias/两侧比例是均值点统计，与本表逐seed指标均值不同；不通过人为调整让两侧比例接近50%。',
        '全部63组均值±样本SD如下。真实数据臂三个显示seed复用一个seed42拟合，SD=0不代表没有泛化不确定性。臂间继承各自冻结组件，GAN−重采样差只能作描述，不能隔离纯GAN因果。',
        independent.md_table(pd.DataFrame(all_rows),list(all_rows[0])),
        '独立[训练期诊断]('+str((train_dir/'all27_training_group_seed_means.csv').resolve()).replace('\\','/')+')显示，三个训练前缀Δ>100的真实行仅6/5/6，原幅度头已近乎拟合这些行。原始轨迹幅度头的训练高值上涨误差下降，外期相同类型误差却增大；现有证据是对新事件迁移失败，不能简单写成普通欠拟合。训练幅度误差与外层最终浓度误差是不同指标，见[分开列出的数值](training_generalization_context.csv)；该拟合后解释不参与选优。',
        '全部54个预定对照相对基线的高值RMSE事件区间如下，负差表示误差较低。区间复用既有5000次完整事件抽样，仅是固定模型在已多次查看验证期的条件波动；不要求全部显著，不据区间重新选优。',
        independent.md_table(ev,['时期','数据臂','设置−基线','高值RMSE差','条件事件95%区间']),
        '相位p是尾部分数加权训练所得，未经自然分布校准。本报告独立重算自然验证Brier、logloss和AUC，并保存固定10分箱诊断；不把p当作已校准的自然概率。全期最高预测日偏移与同一污染事件峰位是不同口径。历史采用t−1及更早真实观测，任务仍为同日估计；当前验证期属于反复使用的探索数据，不是新盲测，不替换原方案。',
        '[189个逐seed指标](all189_per_seed_metrics.csv) · [相位指标](all189_phase_metrics.csv) · [各头效应与交互](head_factorial_effects_per_seed.csv) · [全部54事件区间](all54_conditional_event_intervals.csv) · [来源与核验](report_integrity.json)']
    (REPORT/'完整结果.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    (REPORT/'图注.md').write_text('图1 主期GAN两种环境历史编码下的峰值过程。原始轨迹为17原始非PM变量过去7日展平；统计轨迹为16个过去3日均值及17个过去7日斜率。上升头、相位头或双头替换使用相同模型参数与各自原权重。曲线为三seed预测均值，仅展示，未评价为新集成模型。\n\n图2 全部三期、三数据臂、七种设置的高值日（观测>75）和普通日RMSE；均值±样本SD，非置信区间。升/相/双分别表示上升头/相位头/两头新增环境历史，真实数据三个seed位置复用一个实际拟合。\n\n图3 主期GAN全部33个高值日的固定三组1:1散点。各点为三个seed预测均值，均值点RMSE/Bias和低估/高估比例仅用于展示；正式指标另按各seed计算。相同0–250等比例坐标，无筛选污染日或种子。\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');args=parser.parse_args()
    if not args.run:parser.error('Explicit --run required after root completion/audit/event notice')
    assert not REPORT.exists(),'Refusing overwrite'
    complete=js(OUT/'experiment_complete.json');assert complete['completed'] and complete['actual_new_fits']==84 and complete['prediction_collections']==189
    audit=js(OUT/'integrity_audit.json');assert audit['verified'] and audit.get('status','passed')=='passed'
    protocol=js(OUT/'protocol_before_fitting.json');assert protocol['no_method_or_seed_selection']
    assert set(protocol['cells'])==set(CELLS) and protocol['dimensions']=={'stats':71,'raw':157} and protocol['raw_environment_names']==RAW17
    receipt=js(OUT/'source_integrity_after.json');assert receipt['unchanged'];protected=receipt['source_sha256']
    assert all(sha(p)==s for p,s in protected.items())
    table=csv(OUT/'validation_metrics.csv');phase_table=csv(OUT/'phase_classifier_metrics.csv');fits=csv(OUT/'fit_counts.csv')
    assert len(table)==len(phase_table)==189 and len(fits)==84
    expected={(f,s,a,m) for f in FOLDS for s in SEEDS for a in ARMS for m in CELLS}
    assert set(map(tuple,table[KEYS].to_numpy()))==expected and not table.duplicated(KEYS).any()
    assert set(map(tuple,phase_table[KEYS].to_numpy()))==expected and not phase_table.duplicated(KEYS).any()
    phase_index=phase_table.set_index(KEYS);fast,threshold_table=thresholds();fit_audit=audit_fit_arrays(fits,protocol)
    frames={};metrics=[];phase_rows=[];calibration=[];peak_rows=[];metric_max=formula_max=frozen_max=phase_max=0.
    for row in table.itertuples(index=False):
        key=(row.fold,row.seed,row.arm,row.mode);f=csv(row.predictions_path);frames[key]=f
        m=independent.recompute(f,fast[row.fold]);pm=phase_metrics(f);formula_max=max(formula_max,verify_formula(f))
        for name,value in m.items():
            if name in table.columns:
                if isinstance(value,str):assert getattr(row,name)==value
                else:metric_max=max(metric_max,error(getattr(row,name),value))
        for name,value in pm.items():
            if name in phase_table.columns:phase_max=max(phase_max,error(phase_index.loc[key,name],value))
        metrics.append(dict(zip(KEYS,key),**m,**{k:v for k,v in pm.items() if k not in m}))
        phase_rows.append(dict(zip(KEYS,key),**pm));calibration.extend(calibration_rows(f,key))
        oi=int(np.argmax(f.observed_pm25.to_numpy(float)))
        peak_rows.append(dict(zip(KEYS,key),date=str(f.date.iloc[oi]),observed=float(f.observed_pm25.iloc[oi]),
            predicted=float(f.predicted_pm25.iloc[oi]),lag=float(f.observed_lag1.iloc[oi]),score=float(f.rise_probability.iloc[oi]),
            raw_up=float(f.raw_rise_magnitude.iloc[oi]),up=float(f.rise_magnitude.iloc[oi]),nonrise=float(f.nonrise_magnitude.iloc[oi]),
            base=float(f.base_prediction.iloc[oi]),mix=float(f.mixing_fraction.iloc[oi])))
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in ARMS:
                source=csv(SOURCE/f'fold_{fold}/seed_{seed}'/arm/'density_y_delta_q75/predictions.csv')
                old=csv(BASELINE/f'fold_{fold}/seed_{seed}'/arm/'rise_q75_38_soft/predictions.csv');b=frames[fold,seed,arm,'baseline']
                np.testing.assert_array_equal(b.predicted_pm25.to_numpy(float),old.predicted_pm25.to_numpy(float))
                np.testing.assert_array_equal(b.raw_rise_magnitude.to_numpy(float),old.raw_rise_magnitude.to_numpy(float))
                for mode in CELLS:
                    f=frames[fold,seed,arm,mode];np.testing.assert_array_equal(f.date.to_numpy(),source.date.to_numpy())
                    for field in FROZEN:np.testing.assert_array_equal(f[field].to_numpy(),source[field].to_numpy())
                    frozen_max=max(frozen_max,error(f.source_process_rise_probability,source.rise_probability),
                        error(f.source_density_raw_rise_magnitude,source.raw_rise_magnitude))
                    if not protocol['cells'][mode]['new_phase']:np.testing.assert_array_equal(f.rise_probability.to_numpy(float),b.rise_probability.to_numpy(float))
                    if not protocol['cells'][mode]['new_rise']:np.testing.assert_array_equal(f.raw_rise_magnitude.to_numpy(float),b.raw_rise_magnitude.to_numpy(float))
                for e in ENCODINGS:
                    both=frames[fold,seed,arm,e+'_both'];r=frames[fold,seed,arm,e+'_rise'];p=frames[fold,seed,arm,e+'_phase']
                    np.testing.assert_array_equal(both.raw_rise_magnitude.to_numpy(float),r.raw_rise_magnitude.to_numpy(float))
                    np.testing.assert_array_equal(both.rise_probability.to_numpy(float),p.rise_probability.to_numpy(float))
        for mode in CELLS:
            for seed in SEEDS[1:]:pd.testing.assert_frame_equal(frames[fold,42,'real_only',mode],frames[fold,seed,'real_only',mode],check_exact=True)
    metrics=pd.DataFrame(metrics);summary=independent.summarize(metrics,['fold','arm','mode'],METRICS)
    differences,effects,arms=comparisons(metrics);intervals=audit_intervals(metrics)
    assert (len(summary),len(differences),len(effects),len(arms))==(63,162,270,126)
    REPORT.mkdir();track(__file__);track(independent.__file__)
    save('all189_per_seed_metrics.csv',metrics);save('all63_groups_mean_sd.csv',summary);save('all189_phase_metrics.csv',pd.DataFrame(phase_rows))
    save('phase_fixed10bin_calibration.csv',pd.DataFrame(calibration));save('all189_peak_component_details.csv',pd.DataFrame(peak_rows))
    save('training_thresholds.csv',threshold_table);save('training_array_audit.csv',fit_audit)
    save('cell_minus_baseline_per_seed.csv',differences);save('head_factorial_effects_per_seed.csv',effects);save('data_arm_descriptive_contrasts_per_seed.csv',arms)
    dm=['difference_'+m for m in METRICS]
    save('cell_minus_baseline_mean_sd.csv',independent.summarize(differences,['fold','arm','mode','reference'],dm))
    save('head_factorial_effects_mean_sd.csv',independent.summarize(effects,['fold','arm','encoding','effect','new','reference'],dm))
    save('data_arm_descriptive_contrasts_mean_sd.csv',independent.summarize(arms,['fold','mode','arm','reference_arm'],dm))
    save('all54_conditional_event_intervals.csv',intervals)
    artifacts=figures(frames,summary);text_report(summary,intervals)
    assert all(sha(p)==s for p,s in HASHES.items()) and all(sha(p)==s for p,s in protected.items())
    dump(REPORT/'report_integrity.json',dict(verified=True,new_fits=0,new_generated_rows=0,no_model_loading=True,
        saved_prediction_collections=189,groups=63,training_fits_audited=84,event_interval_rows=54,
        baseline_exact_reproductions=27,frozen_component_collections_checked=189,real_only_reuse_checks=42,
        independent_CSV_metric_max_difference=metric_max,independent_phase_metric_max_difference=phase_max,
        independent_formula_max_difference=formula_max,frozen_component_max_difference=frozen_max,
        independent_encoding_max_abs_difference=float(fit_audit.independent_encoding_max_abs_difference.max()),
        phase_Brier_logloss_AUC_independently_recomputed=True,score_not_claimed_calibrated=True,
        fixed_all7_methods_and_all_seeds_kept=True,no_method_or_seed_selection=True,
        visual_seed_means_not_evaluated_as_new_ensemble=True,scatter_fixed_methods=['baseline','stats_both','raw_both'],
        scatter_high_days=33,scatter_axes_equal_0_to250=True,
        figures=[str(p) for p in artifacts],PNG_dpi=600,PDF_created=False,
        figure_dimensions_mm={'Fig01':[160,90],'Fig02':[160,110],'Fig03':[180,70]},
        no_new_blind_test_claim=True,no_new_RNN_or_physical_mechanism_claim=True,
        source_sha256=HASHES,runner_protected_sources_unchanged=True,
        output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file()}))
    print(json.dumps(dict(completed=True,new_fits=0,report=str(REPORT),metric_max=metric_max,phase_max=phase_max,formula_max=formula_max),ensure_ascii=False))


if __name__=='__main__':main()
