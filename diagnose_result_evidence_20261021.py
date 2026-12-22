"""Post-hoc evidence audit of frozen results, with an omitted zero-fit control."""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from visualize_current_results_20261021 import style,clean,foot,BLUE,ORANGE,BLACK,GREY,RED,UNIT

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'outputs/patent_aligned_reference_20261021/allocation_repair'
OUT=ROOT/'diagnostics/result_evidence_20261021'
SEEDS=[42,2026,3407]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,float_precision='round_trip',dtype={'fold':str})
def md(frame):
    def fmt(value):
        if pd.isna(value):return '—'
        if isinstance(value,(float,np.floating)):return f'{value:.4f}'
        return str(value).replace('|','／')
    lines=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    lines += ['| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None)]
    return '\n'.join(lines)
def main():
    OUT.mkdir(exist_ok=True)
    sources=[SRC/f for f in ['predictions_full_calendar.csv','pooled_metrics.csv','fold_metrics.csv','event_metrics.csv','all_qualifications.json']]
    refs={}
    for city in ['长沙','湘潭','株洲']:
        file=ROOT/f'data/archived_day_reference_v1_20261021/{city}.csv'
        dates=pd.read_csv(file,usecols=['Date'],dtype=str).Date
        assert dates.max()<='2021-02-21'
        refs[city]=pd.read_csv(file,usecols=['Date','PM25_archived_mean'],float_precision='round_trip').set_index('Date').PM25_archived_mean
        sources.append(file)
    hashes={str(p):sha(p) for p in sources}
    p=read(SRC/'predictions_full_calendar.csv')
    assert p.date.max()<='2021-02-21'
    b=p[(p.arm=='R22')&(p.seed==42)].sort_values('date').reset_index(drop=True)
    y=b.reference_pm25.to_numpy();valid=b.evaluable.to_numpy(bool);high=valid&(y>75)
    assert valid.sum()==1020 and high.sum()==117
    zero=((refs['湘潭']+refs['株洲'])/2).reindex(b.date).to_numpy()
    np.testing.assert_allclose(refs['长沙'].reindex(b.date),y,equal_nan=True)
    g=p[p.arm=='G_phys_pool'].pivot(index='date',columns='seed',values='predicted_pm25').reindex(b.date)[SEEDS].to_numpy()
    for seed in SEEDS:
        a=p[(p.arm=='R22')&(p.seed==seed)].sort_values('date')
        np.testing.assert_array_equal(a.predicted_pm25,b.predicted_pm25)
    zpred=b[['fold','date','reference_pm25','evaluable']].copy();zpred['predicted_neighbour_mean']=zero
    zpred.to_csv(OUT/'零训练邻城均值_完整日历.csv',index=False,encoding='utf-8-sig')
    summary=[]
    met=read(SRC/'pooled_metrics.csv')
    emet=read(SRC.parent/'pooled_metrics.csv')
    for arm,label in [('E20','本地环境'),('Nmean','同日邻城直接均值'),('R22','邻城均值＋残差模型'),('G_phys_pool','物化GAN · 配额修复')]:
        if arm=='Nmean':
            e=zero-y
            vals=[np.sqrt(np.mean(e[m]**2)) for m in [valid,high,valid&~high]]
        else:
            m=(emet if arm=='E20' else met)
            vals=m[m.arm==arm][['rmse_all','rmse_high','rmse_clean']].mean().to_numpy()
        summary.append(dict(arm=arm,label=label,rmse_all=vals[0],rmse_high=vals[1],rmse_clean=vals[2]))
    summary=pd.DataFrame(summary).set_index('arm')
    summary.to_csv(OUT/'包含简单对照的误差.csv',encoding='utf-8-sig')
    e0=(b.predicted_pm25.to_numpy()-y)**2
    e1=(g-y[:,None])**2
    benefit=e0-e1.mean(axis=1)
    rows=[]
    for fold in ['2018','2019','2020']:
        m=valid&(b.fold.to_numpy()==fold)
        rows.append(dict(fold=fold,n=int(m.sum()),n_high=int((m&high).sum()),
            overall_sse_gain=float(benefit[m].sum()),high_sse_gain=float(benefit[m&high].sum()),
            baseline_high_rmse=float(np.sqrt(e0[m&high].mean())),
            gan_high_rmse_mean=float(np.sqrt(e1[m&high].mean(axis=0)).mean())))
    folds=pd.DataFrame(rows)
    folds['overall_sse_net_share']=folds.overall_sse_gain/folds.overall_sse_gain.sum()
    folds['high_sse_net_share']=folds.high_sse_gain/folds.high_sse_gain.sum()
    folds.to_csv(OUT/'历史折收益分解.csv',index=False,encoding='utf-8-sig')
    daily=b[['fold','date','reference_pm25','evaluable']].copy()
    daily['sse_gain_seed_mean']=benefit
    daily.to_csv(OUT/'逐日平方误差收益.csv',index=False,encoding='utf-8-sig')
    top=daily.loc[high].sort_values('sse_gain_seed_mean',ascending=False)
    concentration=float(top.sse_gain_seed_mean.head(5).sum()/top.sse_gain_seed_mean.sum())
    other=valid&(b.fold.to_numpy()!='2018')
    other_high=other&high
    other_high_improvement=100*(1-np.sqrt(e1[other_high].mean(axis=0)).mean()/np.sqrt(e0[other_high].mean()))
    events=read(SRC/'event_metrics.csv')
    key=['fold','segment','observed_start','observed_end','observed_peak_date']
    before=events[(events.seed==2026)&(events.arm=='R22')].set_index(key)
    after=events[(events.seed==2026)&(events.arm=='G_phys_pool')].set_index(key)
    assert not before.index.duplicated().any() and before.index.equals(after.index)
    changed=before[['predicted_peak_date','peak_offset_days','matched']].join(
        after[['predicted_peak_date','peak_offset_days','matched']],lsuffix='_baseline',rsuffix='_GAN')
    changed=changed[(changed.peak_offset_days_baseline.fillna(999)!=changed.peak_offset_days_GAN.fillna(999))]
    changed.to_csv(OUT/'seed2026峰日变化.csv',encoding='utf-8-sig')
    assert len(changed)==3
    style()
    fig,axes=plt.subplots(1,3,figsize=(12.0,4.8))
    arms=['Nmean','R22','G_phys_pool'];colors=[GREY,ORANGE,BLUE]
    x=np.arange(3);w=.22
    for j,arm in enumerate(arms):
        vals=summary.loc[arm,['rmse_all','rmse_high','rmse_clean']].to_numpy(float)
        bars=axes[0].barh(x+(j-1)*.24,vals,.22,color=colors[j],label=summary.loc[arm,'label'])
        axes[0].bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    axes[0].set_yticks(x,['整体','高值日','普通日']);axes[0].set_xlim(0,12.5)
    axes[0].set_ylim(2.55,-.55)
    axes[0].set_xlabel(f'RMSE / ({UNIT})');axes[0].set_title('(a) 补入零训练对照',loc='left',pad=12)
    for j,(key,col,label) in enumerate([('baseline_high_rmse',ORANGE,'未扩充'),('gan_high_rmse_mean',BLUE,'物化GAN')]):
        bars=axes[1].bar(x+(j-.5)*.32,folds[key],.32,color=col,label=label)
        axes[1].bar_label(bars,fmt='%.2f',padding=3,fontsize=9)
    axes[1].set_xticks(x,['2018折','2019折','2020折']);axes[1].set_ylim(0,15.3)
    axes[1].set_ylabel(f'高值RMSE / ({UNIT})');axes[1].set_title('(b) 高值收益按历史折拆开',loc='left',pad=12)
    vals=folds.high_sse_gain.to_numpy()
    bars=axes[2].bar(x,vals,.55,color=[BLUE if z>=0 else RED for z in vals])
    axes[2].bar_label(bars,labels=[f'{a:+.1f}' for a in vals],padding=4,fontsize=10)
    axes[2].axhline(0,color=BLACK,lw=.6);axes[2].set_xticks(x,['2018折','2019折','2020折'])
    axes[2].set_ylim(-250,1600);axes[2].set_ylabel(f'高值平方误差下降总量 / ({UNIT})²')
    axes[2].set_title('(c) 改善集中在最早历史折',loc='left',pad=12)
    for ax in axes:clean(ax)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=10,bbox_to_anchor=(.5,1.0))
    foot(fig,'同1020个日期；GAN指标为三seed均值，含失败回退。历史折2018/2019/2020的评价分别从当年3月开始。')
    fig.subplots_adjust(left=.055,right=.985,top=.80,bottom=.19,wspace=.36)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'成果重新核查_对照与跨年稳定性.{ext}')
    plt.close(fig)
    # Display the two already identified regressions, without selecting a new best seed.
    fig,axes=plt.subplots(1,2,figsize=(10.0,4.5))
    peak_details=[]
    for ax,centre,letter in zip(axes,['2020-12-28','2021-01-28'],'ab'):
        day=pd.Timestamp(centre);early=day-pd.Timedelta(days=2)
        sub=b[pd.to_datetime(b.date).between(day-pd.Timedelta(days=3),day+pd.Timedelta(days=3))]
        dates=pd.to_datetime(sub.date)
        ax.plot(dates,sub.reference_pm25,'o-',color=BLACK,lw=1.1,ms=3,label='档案参考')
        ax.plot(dates,sub.predicted_pm25,'o--',color=ORANGE,lw=1.1,ms=3,label='未扩充')
        gp=p[(p.arm=='G_phys_pool')&(p.seed==2026)].set_index('date').reindex(sub.date).predicted_pm25
        ax.plot(dates,gp.to_numpy(),'o-',color=BLUE,lw=1.1,ms=3,label='物化GAN · seed2026')
        ax.axvline(day,color='#888888',ls=':',lw=.6)
        ax.axvline(early,color=BLUE,ls=':',lw=.6,alpha=.6)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.set_title(f'({letter}) 参考峰 {day:%Y-%m-%d} → GAN峰 {early:%m-%d}',loc='left',fontsize=11)
        ax.set_xlabel('日期（月—日）');ax.set_ylabel(f'PM₂.₅ / ({UNIT})')
        vals=np.r_[sub.reference_pm25.to_numpy(),sub.predicted_pm25.to_numpy(),gp.to_numpy()]
        ax.set_ylim(max(0,np.nanmin(vals)-8),np.nanmax(vals)+12)
        row={}
        for arm in ['R22','G_phys_pool']:
            dat=p[(p.arm==arm)&(p.seed==2026)].set_index('date')
            row[arm]=float(dat.loc[str(day.date()),'predicted_pm25']-dat.loc[str(early.date()),'predicted_pm25'])
        ref_delta=float(b.set_index('date').loc[str(day.date()),'reference_pm25']-b.set_index('date').loc[str(early.date()),'reference_pm25'])
        peak_details.append(dict(peak=centre,early=str(early.date()),reference_delta=ref_delta,**row))
        ax.text(.5,-.26,f'28日−26日：参考 {ref_delta:+.2f}，未扩充 {row["R22"]:+.2f}，GAN {row["G_phys_pool"]:+.2f}',
                transform=ax.transAxes,ha='center',fontsize=9)
        clean(ax)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False,fontsize=10)
    foot(fig,'同一个seed2026的两处新增提前2天；局部峰顶高低顺序翻转，不能解释为整条曲线统一滞后。')
    fig.subplots_adjust(left=.07,right=.98,top=.80,bottom=.30,wspace=.22)
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'峰时退步定位_双峰排序翻转.{ext}')
    plt.close(fig)
    note=f'''# 当前结果的补充核查

这是看过已有结果后的探索性诊断，零新增训练，保留所有历史输出。使用独立档案研究参考的同1020日、117个高值日；没有替换原CTGAN表标签，也未读取2021-02-21之后数值。

## 一、上排三个散点为何一致

R22三个seed的全部逐日预测完全相同，最大差为0；本轮固定HGB设置和训练数据下改变random_state没有产生预测差异。原绘图将同一基线重复展示，现修订为一基线加三个GAN种子。三seed指标代表生成随机性的敏感性，不能当作三个独立时期或独立测试。

## 二、漏掉的简单对照

{md(summary.reset_index())}

邻城均值无需拟合，为(湘潭同日PM+株洲同日PM)/2。最新GAN整体RMSE略高于该对照，高值RMSE较低，普通日RMSE更高。此前图表只列R22与GAN，未充分展示这一取舍。E20到R22同时改变邻城信息和残差解码，不能当纯输入消融，也不能把大幅下降归因于GAN或物化损失。

## 三、跨历史折的收益分布

{md(folds)}

平方误差收益按每个日期先平均三个seed的平方误差再求差。2018折贡献整体净收益{folds.iloc[0].overall_sse_net_share:.2%}、高值净收益{folds.iloc[0].high_sse_net_share:.2%}。净贡献比例可出现负数，因为2020折高值误差恶化；不是因果贡献率。三个折对应不同起止的评价期，而非自然年。

其余两个历史折合并仅作敏感性分解，高值RMSE下降约{other_high_improvement:.3f}%；不能删掉最早折或据此另报正式新成绩。117个高值日中，按seed均方误差计算有{int((top.sse_gain_seed_mean>1e-10).sum())}日改善、{int((top.sse_gain_seed_mean<-1e-10).sum())}日变差；最大5个获益日期占净高值平方误差收益{concentration:.2%}。这支持收益集中，尚不支持跨时期稳定。

## 四、峰时退步的具体来源

{md(changed.reset_index())}

seed2026在两个过程新增提前2天，并在2018-12-13改善1天；40个匹配过程保持不变，绝对时间误差和5→8天，MAE 0.125→0.200天。具体峰顶差值：

{md(pd.DataFrame(peak_details))}

差值定义为28日减26日的浓度。小幅浓度变化即可翻转两个邻近峰顶的高低顺序，日峰误差随之跳变；不能继续统一归因于一天滞后。保留原精确峰日指标，不更换指标来掩盖退步。

## 五、目前可以成立的结论

同日区域信息已带来较强拟合；GAN相对同输入R22有局部高值收益，但尚不能称整体优于简单邻城估计，更不能称跨年稳定。物化生成库5/9合格，另外4组回退；开启和关闭协方差损失组的结果还包括资格差异，不能将全部差异解释为单一梯度项的直接效果。三fold原B仍均未触发0.60门槛，属于强制机制消融。

下一轮应把零训练邻城均值纳入固定对照，并同时约束普通日退步与按历史折的高值表现；先解释2020折双峰排序翻转及低浓度类别的生成缺额，再决定是否修改模型。以前试过的简单增权、差分及邻日排序损失不再作为新方法重复堆叠。保留AP、条件GAN与DI/RI软偏好；RI仍是混合平均算子的统计代理。

本补充结论不改写原表历史评分，不启动外层测试。历史评价年份已多次用于开发；不以三seed一致替代独立验证。
'''
    (OUT/'补充核查结论.md').write_text(note,encoding='utf-8')
    assert all(sha(p)==h for p,h in hashes.items())
    manifest=dict(source_hashes=hashes,new_training_runs=0,common_n=1020,high_n=117,
        baseline_seed_predictions_identical=True,source_hashes_unchanged=True,
        earliest_fold_share_overall=float(folds.iloc[0].overall_sse_net_share),
        earliest_fold_share_high=float(folds.iloc[0].high_sse_net_share),
        top5_share_of_net_high_gain=concentration,other_two_folds_high_reduction_pct=float(other_high_improvement),
        raw_results_preserved=True,post_hoc_diagnostic=True,visual_review_complete=False)
    (OUT/'verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string());print(folds.to_string(index=False));print(changed.to_string())
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
