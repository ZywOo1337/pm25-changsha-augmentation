"""Truthful forecast-task report; no training and no same-day score comparison."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

R=Path(__file__).resolve().parent;S=R/'outputs/forecast_daily_pilot_20261022';O=S/'report'
SEEDS=[42,2026,3407]
ORDER=['P_last','N_history','H_CS','H_poll_local','H_poll_region','H_env_local','H_full','G_no_cov','G_phys','D_no_cov','D_phys']
LABELS=['长沙历史持续值','邻城历史均值','长沙PM历史','本地污染物历史','三地污染物历史','本地环境历史','完整历史输入','GAN 关闭DI/RI软损失','GAN 开启DI/RI软损失','真实重复 关闭组匹配','真实重复 物化组匹配']
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def read(p):return pd.read_csv(p,float_precision='round_trip',dtype={'fold':str})
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert js(S/'completion.json')['completed'];assert js(S/'independent_verification.json')['passed']
    O.mkdir(exist_ok=True)
    pred=read(S/'predictions_full_calendar.csv');pool=read(S/'pooled_metrics.csv');folds=read(S/'fold_metrics.csv');means=pool.groupby('arm').mean(numeric_only=True)
    banks=pd.DataFrame(js(S/'all_qualifications.json'));reference=pred[(pred.arm=='H_full')&(pred.seed==42)].sort_values('date')
    n=int(reference.evaluable.sum());nh=int((reference.loc[reference.evaluable,'reference_pm25']>75).sum())
    checks=[]
    for seed in SEEDS:
        table=pool[pool.seed==seed].set_index('arm');g=table.loc['G_phys'];base=table.loc['H_full'];p=table.loc['P_last']
        conditions={'all_gain_vs_full':g.rmse_all<base.rmse_all,'high_gain_at_least5pct':g.rmse_high<=.95*base.rmse_high,
            'ordinary_not_over1pct_worse':g.rmse_clean<=1.01*base.rmse_clean,'beats_persistence_all_high':g.rmse_all<p.rmse_all and g.rmse_high<p.rmse_high,
            'no_more_misses':g.n_missed_events<=base.n_missed_events,'no_more_false_events':g.n_false_predicted_events<=base.n_false_predicted_events,
            'timing_not_worse':g.matched_peak_time_mae<=base.matched_peak_time_mae,
            'beats_no_cov':g.rmse_all<table.loc['G_no_cov','rmse_all'] and g.rmse_high<table.loc['G_no_cov','rmse_high'],
            'beats_matched_duplicate':g.rmse_all<table.loc['D_phys','rmse_all'] and g.rmse_high<table.loc['D_phys','rmse_high']}
        a=folds[(folds.seed==seed)&(folds.arm=='G_phys')].set_index('fold');b=folds[(folds.seed==seed)&(folds.arm=='H_full')].set_index('fold')
        conditions['no_fold_high_over5pct_deterioration']=bool((a.rmse_high<=1.05*b.rmse_high).all())
        checks.append({'seed':seed,**{k:bool(v) for k,v in conditions.items()},'pass':all(conditions.values())})
    qualified=int(banks[(banks.route=='phys')].qualified.sum());decision={'adopt':qualified==9 and all(x['pass'] for x in checks),'qualified_physics_banks':qualified,'total_physics_banks':9,'checks':checks,'development_evidence_only':True}
    (S/'adoption_decision.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=pd.DataFrame([{'方案':l,**{key:means.loc[a,key] for key in ['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']}} for a,l in zip(ORDER,LABELS)])
    summary.to_csv(O/'预测版_主要指标.csv',index=False,encoding='utf-8-sig')
    highest=pool[['arm','seed','peak_date','peak_observed','peak_prediction','maximum_prediction_date','maximum_prediction','global_peak_date_offset_days','highest_event_offset_days']]
    highest.to_csv(O/'最高峰_全部seed.csv',index=False,encoding='utf-8-sig')
    fixed=pred[pred.date.isin(['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28'])]
    fixed.to_csv(O/'固定五峰_全部seed.csv',index=False,encoding='utf-8-sig')
    coverage=reference[['date','reference_pm25','evaluable']].copy()
    coverage['reason']=np.where(~np.isfinite(coverage.reference_pm25),'目标参考缺档',np.where(~coverage.evaluable,'历史输入不可用','可评价'))
    coverage.to_csv(O/'全部日期_覆盖与缺档原因.csv',index=False,encoding='utf-8-sig')
    active=[]
    for row in banks.itertuples():
        history=read(S/f'fold_{row.fold}/seed_{row.seed}/{row.route}/training_history.csv');h=history[history.phase=='adversarial']
        active.append({'fold':row.fold,'seed':row.seed,'route':row.route,'DI_positive_epochs':int((h.diffusion>0).sum()),'RI_positive_epochs':int((h.chemistry>0).sum()),'epochs':len(h)})
    pd.DataFrame(active).to_csv(O/'软约束激活诊断.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path','savefig.dpi':300})
    colors={'P_last':'#888','N_history':'#aaa','G_phys':'#246b90','G_no_cov':'#b27841'}
    with PdfPages(O/'预测版_本轮图册.pdf') as atlas:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(O/f'{name}.{ext}')
            atlas.savefig(fig);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(12,6.1),sharey=True)
        for ax,key,title in zip(axes,['rmse_all','rmse_high','rmse_clean'],[f'整体 {n}日',f'高值 {nh}日',f'普通日 {n-nh}日']):
            v=pool.pivot(index='arm',columns='seed',values=key).loc[ORDER,SEEDS];low=v.min().min();high=v.max().max();span=high-low
            for i,arm in enumerate(ORDER):
                values=v.loc[arm].to_numpy();c=colors.get(arm,'#444');ax.hlines(i,values.min(),values.max(),color=c,lw=1.3)
                ax.scatter(values,np.array([i-.07,i,i+.07]),s=12,color=c,alpha=.5);ax.scatter(values.mean(),i,s=32,color=c)
                ax.text(.99,i,f'{values.mean():.2f}',transform=ax.get_yaxis_transform(),ha='right',va='center',color=c)
            ax.set_title(title,loc='left');ax.set_xlim(low-.1*span,high+.38*span);ax.set_ylim(len(ORDER)-.5,-.5);ax.set_yticks(range(len(ORDER)))
            ax.set_xlabel('RMSE / (μg·m⁻³)');ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='y',length=0)
        axes[0].set_yticklabels(LABELS);fig.subplots_adjust(left=.23,right=.985,top=.9,bottom=.16,wspace=.25)
        fig.text(.5,.035,'仅用目标日前的历史数据；24小时发布缓冲。点为三seed均值，线为范围；失败生成库按原规则整库回退。',ha='center',fontsize=9)
        save(fig,'01_预测回测_全部方案误差')
        def draw(ax,r):
            dates=pd.to_datetime(r.date);ok=r.evaluable.to_numpy();y=r.reference_pm25.to_numpy(copy=True)
            for d in dates[~ok]:ax.axvspan(d-pd.Timedelta(hours=12),d+pd.Timedelta(hours=12),color='#eee',lw=0)
            for arm,c,ls in [('P_last','#999','--'),('H_poll_region','#b27841','-'),('H_full','#246b90','-'),('G_phys','#3c8b72',':')]:
                a=pred[pred.arm==arm].pivot(index='date',columns='seed',values='predicted_pm25').reindex(r.date)[SEEDS].mean(axis=1,skipna=False).to_numpy(copy=True);a[~ok]=np.nan
                ax.plot(dates,a,color=c,lw=1,ls=ls)
            ax.plot(dates,y,color='#222',lw=.95);ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');ax.spines[['top','right']].set_visible(False)
        legend=[Line2D([],[],color=c,ls=ls,label=l) for c,ls,l in [('#222','-','档案参考'),('#999','--','历史持续值'),('#b27841','-','三地污染物历史'),('#246b90','-','完整历史输入'),('#3c8b72',':','预测版物化GAN')]]
        fig,axes=plt.subplots(3,1,figsize=(11.5,7.5))
        for ax,fold in zip(axes,['2018','2019','2020']):
            r=reference[reference.fold==fold];draw(ax,r);ax.set_title(f'{r.date.min()}—{r.date.max()}  可评价{r.evaluable.sum()}/{len(r)}日',loc='left',fontsize=10)
            ax.set_ylim(0,305);ax.set_xlim(pd.Timestamp(r.date.min()),pd.Timestamp(r.date.max()));ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.legend(handles=legend,loc='upper center',ncol=5,frameon=False);fig.subplots_adjust(left=.08,right=.985,top=.90,bottom=.09,hspace=.48)
        fig.text(.5,.025,'黑线保留全部有效参考；灰带无有效预测，不纳入误差评分。预测均值线未平移；缺档保留。',ha='center',fontsize=9)
        save(fig,'02_预测回测_完整历史曲线')
        cases=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28'];fig,axes=plt.subplots(3,2,figsize=(10.8,9))
        for i,day in enumerate(cases):
            ax=axes.flat[i];date=pd.Timestamp(day);r=reference[pd.to_datetime(reference.date).between(date-pd.Timedelta(days=5),date+pd.Timedelta(days=5))];draw(ax,r)
            ax.axvline(date,color='#aaa',ls=':',lw=.7);ax.set_title(day,loc='left',fontsize=10);ax.set_ylim(0,305 if i<3 else 180);ax.xaxis.set_major_locator(mdates.DayLocator(interval=4));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            if day=='2019-09-21':ax.text(.05,.9,'档案参考不足；原表高值来源未明',transform=ax.transAxes,fontsize=9,color='#a23f38')
            elif not bool(r.loc[r.date==day,'evaluable'].iloc[0]):ax.text(.05,.9,'峰日历史输入缺档，未生成预测',transform=ax.transAxes,fontsize=9,color='#a23f38')
        axes.flat[-1].axis('off');axes.flat[-1].legend(handles=legend,loc='upper left',frameon=False)
        fig.subplots_adjust(left=.09,right=.985,top=.95,bottom=.08,hspace=.45,wspace=.25);fig.text(.5,.025,'有效参考完整保留；灰带无有效预测不计分。历史输入不可用的峰仍是覆盖缺陷，不能称峰时问题已解决。',ha='center',fontsize=9)
        save(fig,'03_预测回测_固定五峰')
    completion=js(S/'completion.json');lines=['# PM₂.₅预测任务重建 第一轮结果','',
        '任务已从当天回顾估计改为目标日00时发布的未来24小时日均浓度预测。旧的当天估计模型、合成库及评分均未复用。',
        '', '## 时间定义','',
        '采用24小时可用性缓冲，七日历史为目标日前第8至第2日。例如预测2021-01-05时，仅用2020-12-28至2021-01-03的日数据；最后输入日窗口于2021-01-04 00时闭合，缓冲后在2021-01-05 00时可用。实际发布时延缺少日志，这仍是声明的回测假设。',
        '目标当天真实气象、NO₂、MDA8、长沙/株洲/湘潭真实PM均不作为推理输入。目标日历信息可提前确定。没有将估计曲线或真实值平移来伪造预测。',
        '', '## 本轮完成内容','',
        f'新训练18个GAN及{completion["new_HGB_fits"]}个HGB。33组seed×方案、99组折×seed×方案，所有结果及失败库保留。独立日期键重建和保存模型重放已通过。',
        f'完整评价日历1089天，共同可评价{n}天，其中高值{nh}天（参考＞75 μg/m³），普通日{n-nh}天。历史输入要求使评价样本变化，不能与旧1020日当天估计成绩直接计算提升。',
        '各方案先逐seed合并历史折评分，再平均；独立真实样本基线只拟合一次，三个seed重复行不是三次独立实验。',
        '', '## 全部结果','', '|方案|整体RMSE|高值RMSE|普通日RMSE|漏报片段|误报片段|匹配峰时MAE 天|','|---|---:|---:|---:|---:|---:|---:|']
    for row in summary.itertuples(index=False):lines.append('|'+str(row[0])+'|'+'|'.join(f'{v:.3f}' for v in row[1:])+'|')
    lines += ['',f'物化生成库资格：{qualified}/9；最终采用新物化GAN：{decision["adopt"]}。详细逐seed判据见adoption_decision.json。匹配峰时仅统计可观察且成功匹配片段，必须与漏报一起解读。',
        '', '## 专利主线保留与变化','',
        '保留训练期筛选、AP、逆频率配额、七日LSTM条件生成、DI/RI/峰值软约束、样本与整库验收、父样本权重及真实重复对照。三折B未触发0.60，GAN仍明确属于强制机制消融。',
        'GAN的邻城条件改为历史值。合成的是未来联合状态，但未来环境只能用于生成器训练与质量验收；下游估计器只接收父样本原有历史特征，增加的是合成未来PM标签。HGB直接学习未来目标，不再使用同日邻城均值解码。',
        'RI=NO₂日均+MDA8仍是统计代理，不是化学守恒；DI仍为日BLH乘日风速代理。',
        '', '## 尚未解决的限制','',
        '天气仍来自原表，其上游CTGAN拟合范围和日窗口未能追溯。即使时间索引测试通过，含天气及DI的方案仍不能认证为预处理完全独立；历史污染物对照便于识别这一额外来源。',
        '城市小时档案聚合不是官方认证日均；缺档会切断可观察过程。历史年份已经多次用于开发，当前不是独立泛化确认。',
        '七日历史完整性要求会导致无法发出预测的日期。例如2021-01-05有目标参考，但历史输入不完整，当前无预测且未进入834日评分。图中仍保留该参考峰并标明缺陷，不能宣称这个峰已解决。后续需增加仅用过去信息的缺失值与缺失掩码处理，并单独冻结和评价，不能补造目标值。',
        '本轮未引入目标日气象预报。以后若使用目标日天气，必须取发布时间早于预测发布时刻的真实预报产品，不能用事后实测气象代替。',
        '原图2022—2023年的高值点不在本轮允许的数据范围，不能宣称它已被修复。',
        '', '## 文件','',
        'protocol_before_training.json：新任务冻结协议；calendar_manifest.csv：发布时间/来源/可用性；predictions_full_calendar.csv：完整逐日结果；pooled_metrics.csv：逐seed评分；independent_verification.json：重放核验；adoption_decision.json：最终判断。']
    (O/'预测任务重建_本轮结论.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary.to_string(index=False));print(json.dumps(decision,ensure_ascii=False))

if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
