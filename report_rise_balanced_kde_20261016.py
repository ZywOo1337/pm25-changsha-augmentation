"""Independent zero-fit saved-artifact report of the fixed rise-loss comparison.

Explicit --run only after experiment, independent training audit, and fixed event
intervals complete. No model loading, fitting, generation or method selection.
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

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rise_balanced_kde_20261016'
REPORT=OUT/'report'
SOURCE=ROOT/'outputs/density_rise_20261015'
BASELINE=ROOT/'outputs/peak_rise_process_20261016'
FOLDS=('main','historical_2020','historical_2021')
ARMS=('real_only','bootstrap','parent_epoch100')
SEEDS=(42,2026,3407)
CELLS=('delta38','mse38','balanced_kde38')
NEW=CELLS[1:]
CONTRASTS=(('balanced_kde38','mse38'),('balanced_kde38','delta38'),('mse38','delta38'))
KEYS=['fold','seed','arm','mode']
LABEL=dict(delta38='q75',mse38='MSE',balanced_kde38='Balanced MSE')
ALABEL=dict(real_only='真实数据',bootstrap='配额重采样',parent_epoch100='物化约束GAN')
FLABEL=dict(main='主期',historical_2020='2020期',historical_2021='2021期')
METRICS=('rmse_all','rmse_high','rmse_clean','bias_high','rmse_gt115','rmse_gt150',
    'rmse_high_rise','rmse_high_fall','rmse_high_fast','bias_high_rise','bias_high_fall',
    'bias_high_fast','false_alarm_count','missed_high_count','pollution_precision',
    'pollution_recall','pollution_f1','peak_prediction','maximum_prediction',
    'global_peak_date_offset_days','r2')
FROZEN_FIELDS=('observed_pm25','observed_lag1','rise_probability','reference_rise_probability',
    'raw_nonrise_magnitude','nonrise_magnitude','nonrise_floor_applied','nonrise_upper_applied',
    'base_prediction','gate_probability','mixing_fraction','original_prediction')
HASHES={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    value=np.ascontiguousarray(value)
    return hashlib.sha256(str(value.dtype).encode()+str(value.shape).encode()+value.tobytes()).hexdigest()


def track(path):
    path=Path(path).resolve()
    assert path.suffix.lower()!='.xlsx' and path.name!='supplied_data.csv'
    digest=sha(path)
    assert str(path) not in HASHES or HASHES[str(path)]==digest,path
    HASHES[str(path)]=digest
    return path


def csv(path):return pd.read_csv(track(path),float_precision='round_trip')
def js(path):return json.loads(track(path).read_text(encoding='utf-8-sig'))
def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def save(name,frame):frame.to_csv(REPORT/name,index=False,encoding='utf-8-sig')


def error(actual,expected):
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-10,equal_nan=True)
    difference=np.abs(np.asarray(actual,float)-np.asarray(expected,float))
    return float(np.nanmax(difference)) if difference.size and np.isfinite(difference).any() else 0.


def rmse(value):return float(np.sqrt(np.mean(value**2))) if len(value) else np.nan


def recompute(frame,fast):
    y,p,lag=(frame[k].to_numpy(float) for k in ('observed_pm25','predicted_pm25','observed_lag1'))
    e,delta=p-y,y-lag
    assert np.isfinite(y).all() and np.isfinite(p).all() and (p>=0).all()
    dates=pd.to_datetime(frame.date)
    assert dates.is_unique and dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    assert dates.max()<=pd.Timestamp('2023-08-31')
    result=dict(n=len(y),n_pollution=int((y>75).sum()),mae=float(abs(e).mean()),
        r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),n_negative_prediction=int((p<0).sum()),
        false_alarm_count=int(((y<=75)&(p>75)).sum()),missed_high_count=int(((y>75)&(p<=75)).sum()),
        fast_threshold_training_q90=float(fast))
    for name,mask in [('all',np.ones(len(y),bool)),('high',y>75),('clean',y<=75),
        ('gt115',y>115),('gt150',y>150),('gt200',y>200),
        ('high_rise',(y>75)&(delta>0)),('high_fall',(y>75)&(delta<0)),
        ('high_nonrise',(y>75)&(delta<=0)),('high_fast',(y>75)&(delta>=fast))]:
        residual=e[mask]
        result.update({f'n_{name}':int(mask.sum()),f'rmse_{name}':rmse(residual),
            f'bias_{name}':float(residual.mean()) if len(residual) else np.nan,
            f'mae_{name}':float(abs(residual).mean()) if len(residual) else np.nan,
            f'below_fraction_{name}':float((residual<0).mean()) if len(residual) else np.nan})
    tp=int(((y>75)&(p>75)).sum());fp=result['false_alarm_count'];fn=result['missed_high_count']
    result.update(pollution_precision=tp/(tp+fp) if tp+fp else 0.,pollution_recall=tp/(tp+fn) if tp+fn else 0.,
        pollution_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        rmse_pollution=result['rmse_high'],bias_pollution=result['bias_high'],mae_pollution=result['mae_high'],
        largest_5_error_SSE_fraction=float(np.sort(e**2)[-5:].sum()/np.sum(e**2)))
    oi,pi=int(np.argmax(y)),int(np.argmax(p))
    result.update(peak_date=str(dates.iloc[oi].date()),peak_observed=float(y[oi]),peak_prediction=float(p[oi]),
        maximum_prediction_date=str(dates.iloc[pi].date()),maximum_prediction=float(p[pi]),
        observed_at_maximum_prediction=float(y[pi]),global_peak_date_offset_days=int(pi-oi),
        error_at_observed_maximum=float(e[oi]),error_at_predicted_maximum=float(e[pi]))
    return result


def verify_formula(frame,mode):
    lag=frame.observed_lag1.to_numpy(float);learn=frame.rise_learner_prediction.to_numpy(float)
    assert mode in CELLS
    raw=learn
    up=np.maximum(0.,raw);p=frame.rise_probability.to_numpy(float)
    down=np.clip(frame.raw_nonrise_magnitude.to_numpy(float),0.,lag)
    assert ((p>=0)&(p<=1)).all()
    before=lag+p*up-(1-p)*down;tail=np.maximum(0.,before)
    prediction=frame.base_prediction.to_numpy(float)+frame.mixing_fraction.to_numpy(float)*(tail-frame.base_prediction.to_numpy(float))
    maximum=0.
    for field,expected in [('raw_rise_magnitude',raw),('rise_magnitude',up),('nonrise_magnitude',down),
        ('implied_rise_endpoint',lag+raw),('phase_weight_used',p),('tail_prediction',tail),
        ('phase_tail_prediction',tail),('predicted_pm25',prediction),('predicted_tail_increment',tail-lag),
        ('phase_predicted_increment',tail-lag),
        ('raw_tail_prediction',lag+p*raw-(1-p)*frame.raw_nonrise_magnitude.to_numpy(float))]:
        maximum=max(maximum,error(frame[field],expected))
    np.testing.assert_array_equal(frame.rise_floor_applied.to_numpy(bool),raw<0)
    np.testing.assert_array_equal(frame.phase_tail_floor_applied.to_numpy(bool),before<0)
    return maximum


def training_thresholds():
    thresholds={};records=[]
    for fold in FOLDS:
        folder=SOURCE/f'fold_{fold}/seed_42/real_only/fitted_rises'
        audit=js(folder/'training_audit.json')
        with np.load(track(folder/'density_y_delta_q75_fit_arrays.npz'),allow_pickle=False) as a:
            delta=a['full_delta'][:audit['n_real']].copy()
        fast=float(np.quantile(delta[delta>0],.9,method='linear'));thresholds[fold]=fast
        records.append(dict(fold=fold,n_real=audit['n_real'],n_positive=int((delta>0).sum()),
            threshold=fast,source='original eligible real training positive delta q90',current_validation_used=False))
    return thresholds,pd.DataFrame(records)


def audit_fit_arrays(fits,protocol):
    records=[];cache={}
    for fit in fits.itertuples(index=False):
        model_path=track(fit.model_path);folder=model_path.parent
        if folder not in cache:
            audit=js(folder/'training_audit.json')
            path=track(folder/'source_fit_arrays.npz')
            assert sha(path)==audit['source_npz_sha256']==sha(track(audit['source_npz_path']))
            with np.load(path,allow_pickle=False) as stored:a={key:stored[key].copy() for key in stored.files}
            for key,value in a.items():assert array_sha(value)==audit['all_array_sha256'][key]
            np.testing.assert_array_equal(a['full_delta'],a['full_y']-a['full_x38'][:,20])
            np.testing.assert_array_equal(a['rise_mask'],a['full_delta']>0)
            cache[folder]=(audit,a)
        common,a=cache[folder];mode=fit.mode;mask=a['rise_mask']
        audit=js(folder/f'{mode}_fit_audit.json')
        columns=list(range(38));target='delta'
        x=a['full_x38'][mask][:,columns];y=a['full_delta'][mask]
        w=a['changed_full_weights'][mask]
        assert array_sha(x)==audit['fit_X_sha256'] and array_sha(y)==audit['fit_y_sha256']
        assert array_sha(w)==audit['fit_weight_sha256']
        assert audit['columns']==columns and audit['target']==target
        params=audit['parameters'];assert params['quantile'] is None
        assert params['min_samples_leaf']==20 and params['max_leaf_nodes']==15
        expected_parameters=dict(protocol['new_parameters'],random_state=fit.fit_seed,loss=params['loss'])
        assert audit['parameters']==expected_parameters
        if mode=='mse38':
            assert params['loss']=='squared_error'
            prior_centers=0
        else:
            centers,inverse=np.unique(y,return_inverse=True)
            mass=np.bincount(inverse,weights=w,minlength=len(centers));probabilities=mass/mass.sum()
            with np.load(track(folder/'balanced_prior.npz'),allow_pickle=False) as prior:
                np.testing.assert_array_equal(prior['centers'],centers)
                np.testing.assert_array_equal(prior['probabilities'],probabilities)
            loss=params['loss'];prior_centers=len(centers)
            assert loss['class_name']=='BalancedKDELoss' and loss['sigma']==20 and loss['bandwidth']==20
            assert loss['gaussian_variance_sum']==800 and loss['hessian_lower_bound_before_sample_weight']==.5
            assert loss['n_prior_centers']==prior_centers
            assert loss['centers_sha256']==array_sha(centers) and loss['probabilities_sha256']==array_sha(probabilities)
            assert loss['no_hessian_clipping'] and loss['output_is_location_not_quantile']
            assert loss['prior_has_negative_delta_support'] and loss['risk_weights_applied_once']
        assert audit['frozen_hashes']==common['frozen_hashes']
        records.append(dict(mode=mode,fit_seed=fit.fit_seed,n_real=common['n_real'],n_generated=common['n_generated'],
            n_rise=int(mask.sum()),dimension=len(columns),target=target,prior_centers=prior_centers,fit_weight_sum=float(w.sum()),
            original_generated_weights_exact_point25=bool((a['changed_full_weights'][common['n_real']:] ==.25).all()),
            source_npz_sha256=audit['source_npz_sha256'],fit_X_sha256=array_sha(x),fit_y_sha256=array_sha(y),
            fit_weights_sha256=array_sha(w),model_path=str(model_path)))
    assert len(records)==42 and len(cache)==21
    assert fits.groupby('mode').size().to_dict()=={mode:21 for mode in NEW}
    return pd.DataFrame(records)


def summarize(frame,groups,metrics):
    records=[]
    for key,part in frame.groupby(groups,sort=False,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        record=dict(zip(groups,key));record['display_seed_slots']=len(part)
        record['independent_fitted_seed_models']=1 if record.get('arm')=='real_only' else 3
        for metric in metrics:
            record[metric+'_mean']=float(part[metric].mean());record[metric+'_sd']=float(part[metric].std(ddof=1))
        records.append(record)
    return pd.DataFrame(records)


def comparisons(metrics):
    differences=[];between_arms=[]
    for (fold,seed,arm),group in metrics.groupby(['fold','seed','arm'],sort=False):
        t=group.set_index('mode')
        for mode,reference in CONTRASTS:
            row=dict(fold=fold,seed=seed,arm=arm,mode=mode,reference=reference,
                matched_loss_contrast=reference=='mse38')
            row.update({'difference_'+m:float(t.loc[mode,m]-t.loc[reference,m]) for m in METRICS});differences.append(row)
    for (fold,seed,mode),group in metrics.groupby(['fold','seed','mode'],sort=False):
        t=group.set_index('arm')
        for reference in ('real_only','bootstrap'):
            row=dict(fold=fold,seed=seed,mode=mode,arm='parent_epoch100',reference_arm=reference,
                interpretation='descriptive context; frozen nuisance components also vary by source arm; not isolated GAN causality')
            row.update({'difference_'+m:float(t.loc['parent_epoch100',m]-t.loc[reference,m]) for m in METRICS});between_arms.append(row)
    return pd.DataFrame(differences),pd.DataFrame(between_arms)


def audit_intervals(metrics):
    audit=js(OUT/'event_audit/integrity_audit.json');assert audit['verified'] and audit['new_fits']==0
    table=csv(OUT/'event_audit/all27_event_intervals.csv')
    assert len(table)==27
    assert set(zip(table.method,table.reference))==set(CONTRASTS)
    assert not table.duplicated(['fold','arm','method','reference']).any()
    for row in table.itertuples(index=False):
        t=metrics[metrics.fold.eq(row.fold)&metrics.arm.eq(row.arm)].pivot(index='seed',columns='mode',values='rmse_high')
        error(float((t[row.method]-t[row.reference]).mean()),row.difference_high_rmse)
        assert row.conditional_95pct_lower<=row.conditional_95pct_upper
    return table


def style():
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':7,
        'axes.labelsize':7,'axes.titlesize':7,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.linewidth':.55,'lines.linewidth':.9,'xtick.major.width':.5,'ytick.major.width':.5,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'xtick.direction':'in','ytick.direction':'in',
        'mathtext.fontset':'stix','legend.fontsize':6.5,'legend.frameon':False,
        'svg.fonttype':'path','axes.unicode_minus':True,'figure.facecolor':'white','savefig.facecolor':'white'})


def axes_style(ax):
    ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    ax.tick_params(pad=2)


def figures(frames,summary):
    style();folder=REPORT/'figures';folder.mkdir()
    mm=1/25.4;artifacts=[];plot_rows=[]
    fig,ax=plt.subplots(figsize=(160*mm,90*mm));fig.subplots_adjust(left=.105,right=.975,bottom=.19,top=.81)
    source=frames['main',42,'parent_epoch100','delta38'];dates=pd.to_datetime(source.date)
    mask=dates.between('2023-01-05','2023-01-15');assert int(mask.sum())==11
    ax.plot(dates[mask],source.observed_pm25.to_numpy(float)[mask],color='black',marker='o',ms=2.5,lw=1.05,label='观测')
    colors=['#0072B2','#D55E00','#009E73','#8B5AA9'];markers=['s','^','D','v'];linestyles=['-','--','-.',':']
    for mode,color,marker,ls in zip(CELLS,colors,markers,linestyles):
        values=np.stack([frames['main',seed,'parent_epoch100',mode].predicted_pm25.to_numpy(float) for seed in SEEDS])
        mean=values.mean(axis=0)
        ax.plot(dates[mask],mean[mask],color=color,marker=marker,ms=2.3,lw=.85,ls=ls,label=LABEL[mode])
        for i in np.flatnonzero(mask):
            plot_rows.append(dict(figure='Fig01',mode=mode,date=str(dates.iloc[i].date()),observed=float(source.observed_pm25.iloc[i]),
                predicted_seed_mean=float(mean[i]),predicted_seed_min=float(values[:,i].min()),predicted_seed_max=float(values[:,i].max())))
    axes_style(ax);ax.set_ylabel('PM₂.₅/(μg·m⁻³)');ax.set_xlabel('日期（2023年）')
    ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.28),ncol=4,columnspacing=1.1,handlelength=2.)
    for ext in ('png','svg'):
        path=folder/f'Fig01_主期GAN三种损失峰值过程.{ext}';fig.savefig(path,dpi=600);artifacts.append(path)
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(160*mm,90*mm),sharey=True)
    fig.subplots_adjust(left=.115,right=.985,bottom=.2,top=.89,wspace=.2,hspace=.28)
    arm_colors={'real_only':'#4A4A4A','bootstrap':'#0072B2','parent_epoch100':'#D55E00'}
    arm_markers={'real_only':'o','bootstrap':'s','parent_epoch100':'^'}
    for ri,metric in enumerate(('rmse_high','rmse_clean')):
        values=summary[metric+'_mean'].to_numpy();sd=summary[metric+'_sd'].to_numpy()
        low=max(0.,float(np.min(values-sd))-.7);high=float(np.max(values+sd))+.7
        for ci,fold in enumerate(FOLDS):
            ax=axs[ri,ci]
            for ai,arm in enumerate(ARMS):
                part=summary[summary.fold.eq(fold)&summary.arm.eq(arm)].set_index('mode').loc[list(CELLS)]
                y=np.arange(3)+(ai-1)*.18
                ax.errorbar(part[metric+'_mean'],y,xerr=part[metric+'_sd'],fmt=arm_markers[arm],
                    color=arm_colors[arm],ms=2.6,lw=.55,capsize=1.5)
            ax.set_yticks(np.arange(3),['BMSE' if m=='balanced_kde38' else LABEL[m] for m in CELLS]);ax.set_ylim(2.5,-.5)
            ax.set_xlim(low,high);ax.xaxis.set_major_locator(MaxNLocator(3));axes_style(ax)
            if ri==0:ax.set_title(FLABEL[fold],pad=4)
            if ci==0:ax.set_ylabel('高值日' if ri==0 else '普通日',labelpad=8)
            if ri==1:ax.set_xlabel('RMSE/(μg·m⁻³)')
    handles=[Line2D([],[],color=arm_colors[a],marker=arm_markers[a],ls='none',ms=3,label=ALABEL[a]) for a in ARMS]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.025),ncol=3,columnspacing=1.6)
    for ext in ('png','svg'):
        path=folder/f'Fig02_三期全部数据臂损失RMSE.{ext}';fig.savefig(path,dpi=600);artifacts.append(path)
    plt.close(fig)
    save('figure_peak_values.csv',pd.DataFrame(plot_rows))
    return artifacts


def fmt(value):return '—' if pd.isna(value) else f'{float(value):.2f}'


def md_table(frame,columns):
    lines=['|'+'|'.join(columns)+'|','|'+'|'.join('---' for _ in columns)+'|']
    for row in frame[columns].itertuples(index=False,name=None):lines.append('|'+'|'.join(str(v) for v in row)+'|')
    return '\n'.join(lines)


def text_report(summary,intervals):
    table=[]
    for fold in FOLDS:
        for arm in ARMS:
            for mode in CELLS:
                r=summary[summary.fold.eq(fold)&summary.arm.eq(arm)&summary['mode'].eq(mode)].iloc[0]
                table.append({'验证期':FLABEL[fold],'数据臂':ALABEL[arm],'固定格':LABEL[mode],
                    '高值RMSE':f'{r.rmse_high_mean:.2f}±{r.rmse_high_sd:.2f}',
                    '普通日RMSE':f'{r.rmse_clean_mean:.2f}±{r.rmse_clean_sd:.2f}',
                    '高值快升RMSE':fmt(r.rmse_high_fast_mean),'高值回落RMSE':fmt(r.rmse_high_fall_mean),
                    '误报数':fmt(r.false_alarm_count_mean),'观测峰日预测':fmt(r.peak_prediction_mean),
                    '全期最高预测日偏移/d':fmt(r.global_peak_date_offset_days_mean)})
    rows=pd.DataFrame(table)
    interval_rows=intervals.copy()
    interval_rows['验证期']=interval_rows.fold.map(FLABEL);interval_rows['数据臂']=interval_rows.arm.map(ALABEL)
    interval_rows['固定对比']=interval_rows.method.map(LABEL)+' − '+interval_rows.reference.map(LABEL)
    interval_rows['高值RMSE差']=interval_rows.difference_high_rmse.map(fmt)
    interval_rows['条件事件重采样95%区间']=interval_rows.apply(lambda r:f'[{r.conditional_95pct_lower:.3f}, {r.conditional_95pct_upper:.3f}]',axis=1)
    body=['本轮固定比较上升专家的q75、普通MSE和Gaussian-KDE Balanced MSE。新增42次上升专家拟合，精确复用旧q75（delta38）；全部三法使用相同38列、正Δ训练行与权重，叶阈值20/最大叶数15、其他模型、组合公式与合格GAN池冻结。没有新增生成器、样本或方法选择。',
        '主要匹配对照是Balanced MSE−MSE，两法除损失外参数相同；另完整保留Balanced MSE−q75与MSE−q75。新方法输出是位置估计，不是q75升级；最终混合估计器也不能直接称为条件分位数。',
        '该Balanced MSE是[Ren等原始方法](https://arxiv.org/html/2203.16427)的固定全量Gaussian-KDE先验适配，不是小批次BMC复现。先验中心来自同一正Δ训练标签，质量来自相同真实密度权重与合成行0.25权重，聚合后归一化；sigma与带宽均预固定20，未声称最优。这些是统计尺度，不是大气物理常数。Gaussian先验在负Δ也有支撑，最终仍先对预测浓度涨幅作原非负floor。',
        '人工训练风险权重与生成配额所定义的标签平衡，不等于自然验证分布的无偏性；该数据上的标签漂移假设尚未验证。Balanced MSE的改进或代价都不能归因于新增物化机制。',
        '表内为三个显示seed的均值±样本标准差；真实数据臂三个位置复用同一个seed42拟合，标准差为0不代表没有泛化不确定性。GAN与重采样臂同时继承各自冻结组件，臂间差异仅作描述，不能单独归因于GAN生成。',
        md_table(rows,list(rows.columns)),
        '全部27个预定损失配对的事件区间如下，含9组Balanced MSE−MSE和18组相对q75的对照。差值为三seed配对RMSE差的均值，负值表示该组误差较低。区间来自既有5000次完整高值事件重采样，仅描述固定模型在反复查看验证期上的条件波动，不是新盲测置信证据，不作p值或选优。',
        md_table(interval_rows,['验证期','数据臂','固定对比','高值RMSE差','条件事件重采样95%区间']),
        '表中的全期最高预测日偏移，定义为全验证期最高预测日减全验证期观测最高日；它不是同一污染事件的峰位偏移，不能混用。Fig01固定展示主期GAN三种损失及全部三seed均值，没有挑选最好seed；Fig02展示全部三期、三数据臂和三种损失。小幅高值RMSE变化不能解释为解决了突增峰值，误报、普通日、回落与峰位代价均保留。容量实验与损失实验分别保留完整结果，不跨实验挑期或挑种子。现有验证期已被多轮探索使用，本轮结果不替换原内层选择。',
        '[全部逐seed指标](all81_per_seed_metrics.csv) · [损失匹配及q75配对差](matched_loss_contrasts_per_seed.csv) · [报告核验](report_integrity.json)']
    (REPORT/'完整结果.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    captions='''图1 主期2023年1月5—15日观测PM₂.₅与GAN数据臂q75、MSE、Gaussian-KDE Balanced MSE的预测。曲线为三个显示seed的预测均值，未绘制置信区间或挑选单个seed。全部方法固定38列、正增量训练样本和权重及其余组件；两新方法是位置估计，不能标作q75。\n\n图2 三个验证期全部数据臂和固定格的高值日（观测>75 μg·m⁻³）及普通日（≤75）RMSE。BMSE为本轮Gaussian-KDE Balanced MSE的图内简写。点及误差线为三个显示seed的均值±样本标准差，不是置信区间；真实数据臂三个位置来自同一seed42实际拟合。\n'''
    (REPORT/'图注.md').write_text(captions,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if not args.run:parser.error('Explicit --run required after root completion notice')
    assert not REPORT.exists(),'Refusing to overwrite report'
    complete=js(OUT/'experiment_complete.json');assert complete['completed'] and complete['actual_new_rise_regressor_fits']==42
    audit=js(OUT/'integrity_audit.json');assert audit['verified'] and audit.get('status','passed')=='passed'
    protocol=js(OUT/'protocol_before_fitting.json');assert protocol['no_method_selection']
    assert protocol['methods']==list(CELLS) and protocol['all_methods_same_X38_delta_positive_mask_density_weights']
    assert protocol['parameter_changes_from_q75_reference']==['loss','quantile']
    assert protocol['fixed_capacity']==dict(min_samples_leaf=20,max_leaf_nodes=15)
    assert protocol['sigma']==protocol['prior_bandwidth']==20
    assert protocol['new_output_is_location_not_q75'] and protocol['parameters_between_new_methods_differ_only_in_loss']
    source_receipt=js(OUT/'source_integrity_after.json');assert source_receipt['unchanged']
    protected=source_receipt['source_sha256']
    assert all(sha(p)==digest for p,digest in protected.items())
    table=csv(OUT/'validation_metrics.csv');fits=csv(OUT/'fit_counts.csv')
    assert len(table)==81 and len(fits)==42 and not table.duplicated(KEYS).any()
    expected={(f,s,a,m) for f in FOLDS for s in SEEDS for a in ARMS for m in CELLS}
    assert set(map(tuple,table[KEYS].to_numpy()))==expected
    thresholds,threshold_table=training_thresholds();fit_ledger=audit_fit_arrays(fits,protocol)
    frames={};rows=[];formula_max=metric_max=frozen_max=0.
    for row in table.itertuples(index=False):
        f=csv(row.predictions_path);key=(row.fold,row.seed,row.arm,row.mode);frames[key]=f
        assert len(f)==(549 if row.fold=='main' else 365)
        values=recompute(f,thresholds[row.fold]);formula_max=max(formula_max,verify_formula(f,row.mode))
        for name,value in values.items():
            if name in table.columns:
                if isinstance(value,str):assert getattr(row,name)==value
                else:metric_max=max(metric_max,error(getattr(row,name),value))
        rows.append(dict(zip(KEYS,key),**values))
    for fold in FOLDS:
        for seed in SEEDS:
            for arm in ARMS:
                source=csv(SOURCE/f'fold_{fold}/seed_{seed}'/arm/'density_y_delta_q75/predictions.csv')
                baseline=csv(BASELINE/f'fold_{fold}/seed_{seed}'/arm/'rise_q75_38_soft/predictions.csv')
                for mode in CELLS:
                    f=frames[fold,seed,arm,mode]
                    np.testing.assert_array_equal(f.date.to_numpy(),source.date.to_numpy())
                    for field in FROZEN_FIELDS:
                        np.testing.assert_array_equal(f[field].to_numpy(),source[field].to_numpy())
                    frozen_max=max(frozen_max,error(f.source_density_raw_rise_magnitude,source.raw_rise_magnitude))
                f=frames[fold,seed,arm,'delta38']
                np.testing.assert_array_equal(f.predicted_pm25.to_numpy(float),baseline.predicted_pm25.to_numpy(float))
                np.testing.assert_array_equal(f.raw_rise_magnitude.to_numpy(float),baseline.raw_rise_magnitude.to_numpy(float))
        for mode in CELLS:
            for seed in SEEDS[1:]:pd.testing.assert_frame_equal(frames[fold,42,'real_only',mode],frames[fold,seed,'real_only',mode],check_exact=True)
    metrics=pd.DataFrame(rows);summary=summarize(metrics,['fold','arm','mode'],METRICS)
    differences,between_arms=comparisons(metrics)
    intervals=audit_intervals(metrics)
    assert len(summary)==27 and len(differences)==81 and len(between_arms)==54
    REPORT.mkdir()
    track(__file__)
    save('all81_per_seed_metrics.csv',metrics);save('all27_groups_mean_sd.csv',summary)
    save('training_thresholds.csv',threshold_table);save('training_array_audit.csv',fit_ledger)
    save('matched_loss_contrasts_per_seed.csv',differences)
    save('data_arm_descriptive_contrasts_per_seed.csv',between_arms)
    difference_metrics=['difference_'+m for m in METRICS]
    save('matched_loss_contrasts_mean_sd.csv',summarize(differences,['fold','arm','mode','reference'],difference_metrics))
    save('data_arm_descriptive_contrasts_mean_sd.csv',summarize(between_arms,['fold','mode','arm','reference_arm'],difference_metrics))
    save('all27_conditional_event_intervals.csv',intervals)
    artifacts=figures(frames,summary);text_report(summary,intervals)
    assert all(sha(path)==digest for path,digest in HASHES.items())
    assert all(sha(path)==digest for path,digest in protected.items())
    dump(REPORT/'report_integrity.json',dict(verified=True,new_fits=0,new_generated_rows=0,
        saved_prediction_collections=81,groups=27,training_fits_audited=42,
        frozen_source_comparisons=81,baseline_exact_reproductions=27,real_only_reuse_checks=18,
        event_interval_rows=27,independent_CSV_metric_max_difference=metric_max,
        independent_formula_max_difference=formula_max,frozen_component_max_difference=frozen_max,
        figures=[str(p) for p in artifacts],figure_size_mm=[160,90],PNG_dpi=600,PDF_created=False,
        no_model_loading=True,no_method_or_seed_selection=True,no_new_blind_test_claim=True,
        fixed_loss_contrasts=[list(pair) for pair in CONTRASTS],
        all_methods_same_X38_positive_delta_weights_and_frozen_nuisance=True,
        Gaussian_KDE_prior_reconstructed_exactly=True,new_outputs_are_location_not_q75=True,
        GAN_data_arm_contrasts_are_descriptive_not_pure_causal=True,
        source_sha256=HASHES,runner_protected_sources_unchanged=True,
        output_sha256={str(p.relative_to(REPORT)):sha(p) for p in REPORT.rglob('*') if p.is_file()}))
    print(json.dumps(dict(completed=True,new_fits=0,report=str(REPORT),metric_max=metric_max,formula_max=formula_max),ensure_ascii=False))


if __name__=='__main__':main()
