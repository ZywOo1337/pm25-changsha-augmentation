"""Truthful report for the fixed paired hourly-information diagnostic, no fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_recency_sensitivity_20261024'
DEST=OUT/'report'
ARMS=['PM_history_24h','PM_history_3h']
LABEL={ARMS[0]:'24 小时缓冲情景',ARMS[1]:'3 小时缓冲假设情景'}
COLOR={ARMS[0]:'#777777',ARMS[1]:'#007C83'}
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
DISPLAY=['n','rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
CN={'n':'天数','rmse_all':'整体RMSE','rmse_high':'高值RMSE','rmse_clean':'普通RMSE',
    'n_missed_events':'漏报过程','n_false_predicted_events':'误报过程','matched_peak_time_mae':'匹配峰时MAE/天'}

def js(p): return json.loads(p.read_text(encoding='utf-8'))
def markdown(df):
    lines=['| '+' | '.join(df.columns)+' |','| '+' | '.join(['---']*len(df.columns))+' |']
    for r in df.itertuples(index=False,name=None):
        lines.append('| '+' | '.join('—' if pd.isna(v) else (f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)) for v in r)+' |')
    return '\n'.join(lines)
def save(fig,name,pdf):
    for ext in ['png','pdf','svg']:fig.savefig(DEST/f'{name}.{ext}',dpi=300,facecolor='white')
    pdf.savefig(fig,facecolor='white');plt.close(fig)

def main():
    completion=js(OUT/'completion.json');assert completion['completed']
    audit=js(OUT/'independent_verification.json') if (OUT/'independent_verification.json').exists() else {}
    DEST.mkdir(exist_ok=True)
    protocol=js(OUT/'protocol_before_training.json')
    p=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip');p['date']=pd.to_datetime(p.date)
    m=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip')
    assert p.date.max()<=pd.Timestamp('2021-02-21')
    for flag in ['paired_evaluable','common1033','common834']:
        a=p[(p.arm==ARMS[0])&p[flag]].sort_values('date');b=p[(p.arm==ARMS[1])&p[flag]].sort_values('date')
        assert a.date.tolist()==b.date.tolist()
        np.testing.assert_array_equal(a.reference_pm25.to_numpy(),b.reference_pm25.to_numpy())
    avg=m[m.fold=='pooled'].copy()
    allpair=avg[avg.scope=='all_paired'].set_index('arm');old=allpair.loc[ARMS[0]];new=allpair.loc[ARMS[1]]
    changes={k:100*(1-new[k]/old[k]) for k in ['rmse_all','rmse_high','rmse_clean']}
    supported=bool(new.rmse_all<old.rmse_all and new.rmse_high<old.rmse_high)
    peaks=pd.read_csv(OUT/'fixed_five_peaks.csv',float_precision='round_trip')
    peaks.loc[peaks.reference_at_anchor.isna(),'window_max_offset_from_anchor_days']=np.nan
    peaks.to_csv(DEST/'固定五日_缺失参考不计算偏移.csv',index=False,encoding='utf-8-sig')
    avg.to_csv(DEST/'各相同日期集合_完整汇总.csv',index=False,encoding='utf-8-sig')
    m.to_csv(DEST/'全部逐折与合并指标.csv',index=False,encoding='utf-8-sig')
    highest=['arm','fold','scope','peak_date','peak_observed','peak_prediction','maximum_prediction_date','maximum_prediction','global_peak_date_offset_days','highest_event_matched','highest_event_offset_days']
    m[highest].to_csv(DEST/'最高峰_各折及合并.csv',index=False,encoding='utf-8-sig')
    decision={'protocol':str(OUT/'protocol_before_training.json'),'descriptive_information_hypothesis_supported':supported,
              'paired_n':int(old.n),'rmse_change_pct':changes,'operational_availability_verified':False,
              'promote_to_final_model':False,'complete_patent_method_validated':False,'six_HGB_fits_no_GAN':True,
              'reason':'Fixed hypothetical timeliness contrast, reused development years; no operational publication records; full patent method not included.'}
    (DEST/'结论判据.json').write_text(json.dumps(decision,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.titlesize':11,'axes.labelsize':10,
                         'xtick.labelsize':9,'ytick.labelsize':9,'axes.unicode_minus':False,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.linewidth':.8,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    with PdfPages(DEST/'输入时效机制诊断_图册.pdf') as pdf:
        fig=plt.figure(figsize=(10.8,9));gs=fig.add_gridspec(2,2,height_ratios=[1.35,.75],hspace=.36,wspace=.24)
        for idx,arm in enumerate(ARMS):
            ax=fig.add_subplot(gs[0,idx]);g=p[(p.arm==arm)&p.paired_evaluable];high=g.reference_pm25>75
            ax.scatter(g.loc[~high,'reference_pm25'],g.loc[~high,'predicted_pm25'],s=10,color='#aeb4b5',alpha=.55,edgecolors='none')
            ax.scatter(g.loc[high,'reference_pm25'],g.loc[high,'predicted_pm25'],s=22,facecolors='none',edgecolors=COLOR[arm],lw=.8)
            lim=max(300,10*np.ceil(max(g.reference_pm25.max(),g.predicted_pm25.max())/10))
            ax.plot([0,lim],[0,lim],color='#333333',ls='--',lw=1);ax.set_xlim(0,lim);ax.set_ylim(0,lim);ax.set_aspect('equal')
            ax.set_xlabel('参考 PM₂.₅ / (μg·m⁻³)');ax.set_ylabel('预测 PM₂.₅ / (μg·m⁻³)');ax.set_title(f'({chr(97+idx)}) {LABEL[arm]}',pad=10)
            z=allpair.loc[arm];ax.text(.045,.94,f'n = {int(z.n)}\n$R^2$ = {z.r2:.3f}\nRMSE = {z.rmse_all:.2f}\n高值 RMSE = {z.rmse_high:.2f}',transform=ax.transAxes,va='top',fontsize=10,linespacing=1.5)
            ax.tick_params(direction='in')
        ax=fig.add_subplot(gs[1,:]);x=np.arange(3);width=.30
        for index,arm in enumerate(ARMS):
            values=allpair.loc[arm,['rmse_all','rmse_high','rmse_clean']].to_numpy(float)
            bars=ax.bar(x+(index-.5)*width,values,width,color=COLOR[arm],label=LABEL[arm],alpha=.88)
            ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=10)
        ax.set_xticks(x);ax.set_xticklabels(['整体','高值（>75 μg·m⁻³）','普通日']);ax.set_ylabel('RMSE / (μg·m⁻³)')
        ax.set_ylim(0,allpair[['rmse_all','rmse_high','rmse_clean']].to_numpy(float).max()*1.22)
        ax.set_title('(c) 同一日期集合、同一训练日期、同一特征形式与模型',loc='left',pad=13);ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
        fig.suptitle('输入时效机制诊断：只改变预测前可用信息的截止时刻',y=.98,fontsize=14)
        fig.subplots_adjust(left=.10,right=.97,top=.90,bottom=.115)
        fig.text(.5,.05,'每折各拟合一次（seed 42），共 6 个 HGB；灰点≤75，空心点>75 μg·m⁻³。无 GAN、气象或目标日实测输入。',ha='center',fontsize=9)
        fig.text(.5,.025,'3 小时发布缓冲与小时档案时区尚未独立认证；本图属于假设情景诊断，不能视为已验证的业务预报成绩。',ha='center',fontsize=9)
        save(fig,'01_时效诊断_同样本散点与误差',pdf)
        fig,axs=plt.subplots(3,2,figsize=(11.8,9.4),gridspec_kw={'hspace':.5,'wspace':.22})
        reference=p[p.arm==ARMS[0]].sort_values('date')
        for ax,ds,panel in zip(axs.flat,ANCHORS,'abcde'):
            day=pd.Timestamp(ds);lo=day-pd.Timedelta(days=5);hi=day+pd.Timedelta(days=5);g=reference[reference.date.between(lo,hi)]
            ax.plot(g.date,g.reference_pm25,color='#242424',lw=1.4,label='日参考值',zorder=5)
            for arm in ARMS:
                zz=p[(p.arm==arm)&p.date.between(lo,hi)].sort_values('date')
                ax.plot(zz.date,zz.predicted_pm25,color=COLOR[arm],lw=1.3,label=LABEL[arm])
            ax.axvline(day,color='#999999',lw=.7,ls=':');ax.set_xlim(lo,hi);ax.set_ylim(0,310 if ds=='2018-12-01' else 220)
            ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');ax.set_title(f'({panel}) {ds}',loc='left',pad=7)
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.tick_params(direction='in')
            val=g.loc[g.date.eq(day),'reference_pm25'].iloc[0]
            ax.text(.025,.93,f'当日参考值 {val:.1f}' if pd.notna(val) else '当日参考缺失，无法评价该点',transform=ax.transAxes,va='top',fontsize=9)
        ax=axs.flat[-1];ax.axis('off')
        handles=[Line2D([0],[0],color='#242424',lw=1.4,label='日参考值')]+[Line2D([0],[0],color=COLOR[a],lw=1.3,label=LABEL[a]) for a in ARMS]
        ax.legend(handles=handles,loc='upper left',frameon=False,fontsize=10)
        ax.text(.03,.52,'两个情景均在目标日 00:00 发布。\n最新观测截至发布前 24 或 3 小时。\n采用相同的 168 小时历史特征形式。\n固定五日期全部展示；曲线未平移。\n此诊断不包含专利完整流程或 GAN。\n3 小时发布缓冲尚未经业务核实。',transform=ax.transAxes,va='top',fontsize=10,linespacing=1.6)
        fig.suptitle('固定日期对照：更近期的历史信息能改善哪些过程',y=.985,fontsize=14)
        fig.subplots_adjust(left=.08,right=.98,top=.93,bottom=.075)
        fig.text(.5,.02,'参考值缺失处保持空白；窗口最大预测日期只是诊断，不能替代污染过程事件匹配。',ha='center',fontsize=9)
        save(fig,'02_时效诊断_固定五日期',pdf)
    table=avg[['arm','scope']+DISPLAY].rename(columns=CN)
    fold=m[(m.scope=='all_paired')&(m.fold!='pooled')][['fold','arm']+DISPLAY].rename(columns=CN)
    focused=peaks[['anchor_date','arm','reference_at_anchor','prediction_at_anchor','window_max_prediction_date','window_max_offset_from_anchor_days']]
    tailtext=f'''2018 折的 1034 个训练日中，目标日均 ≥200 μg·m⁻³ 仅 5 日。预测发布前最近长沙小时值 ≥240 的训练样本只有 2 日：264 对应后续目标日均 117.42，275 对应 156.92。因此，前夜出现 248 的小时浓度，不保证次日日均应达到 270；训练样本中存在“前夜很高、随后日均下降”的情况。最高峰低估未必是代码错位，也可能涉及稀少极端样本、日均与小时量的差异，以及模型对过程持续性的表达。上述只是一项**事后诊断**，这些阈值未用于新调参或规则修正，不能由两个样本推断完整机制。

来源：[训练尾部数量]({(OUT/'training_tail_support_diagnostic.csv').as_posix()})、[2018 折高末小时样本]({(OUT/'fold2018_high_last_PM_training_cases_diagnostic.csv').as_posix()})。'''
    support='支持“输入时效是部分误差来源”的描述性假设' if supported else '尚不支持整体与高值误差同时改善的描述性假设'
    text=f'''# 输入时效机制诊断（2026-10-24）

这是独立的六次 HGB 拟合对照，不是上一轮 42 次拟合的参数续调，也不包含专利完整方法或 GAN。目的仅是检验此前假设 24 小时发布缓冲所屏蔽的近期历史信息，是否与预测误差有关。

## 结论

在两组完全相同的 {int(old.n)} 个可评日期上，24 小时缓冲情景→3 小时缓冲假设情景：

- 整体 RMSE：{old.rmse_all:.3f}→{new.rmse_all:.3f}，下降 {changes['rmse_all']:.2f}%。
- 高值 RMSE：{old.rmse_high:.3f}→{new.rmse_high:.3f}，下降 {changes['rmse_high']:.2f}%。
- 普通日 RMSE：{old.rmse_clean:.3f}→{new.rmse_clean:.3f}，下降 {changes['rmse_clean']:.2f}%。
- 漏报过程：{old.n_missed_events:.0f}→{new.n_missed_events:.0f}；误报过程：{old.n_false_predicted_events:.0f}→{new.n_false_predicted_events:.0f}；匹配峰时 MAE：{old.matched_peak_time_mae:.3f}→{new.matched_peak_time_mae:.3f} 天。

这些结果{support}。全部三个历史折、五个固定日期及失败情况均保留。不同事件的幅度和时间变化必须分别看，不能只展示改善最大的一个峰。**3 小时发布缓冲和小时档案时区未独立认证，且开发年份被重复使用；不将本轮候选直接晋升为最终方法或宣称业务预报已验证。**

**最高峰仍未修复。** 2018-12-01 参考 270.29，预测仅从 108.74 升至 116.34；固定窗口最大预测日期从次日延至后两日。2021-01-05 参考 185.33，预测从 62.57 升至 99.30，窗口最大预测晚两日缩短至晚一日，仍明显偏低。2020-12-28 参考 149.54，预测从 140.54 降至 116.77，反而退步。窗口最大点偏移与事件匹配指标有不同定义，不能混称。

## 固定对照方法

1. 在目标日 D 的 00:00 发布预测，目标保持既有 D01 至 D+1 00 小时聚合参考。只读取至 2021-02-21 的已缓存数据。
2. 采用同一三城 PM 小时来源，两个情景分别取截至发布前 24 小时和 3 小时的过去 168 小时。不同之处是输入截止时点，特征形式一致。
3. 特征包括七个 24 小时窗口均值及覆盖数、近 24 小时最近值及年龄、最近 6 小时均值/极值、6 小时变化、24/72 小时均值。24/72/6 小时均值分别至少需 20/60/4 个有效小时；缺失保持 NaN。
4. 两情景的训练日期严格配对，使用相同的三段历史训练截止和 7 天空档。HGB 参数固定，seed 42，每折两次拟合，共 6 次。没有选择较好 seed。
5. 没有使用天气、日历、目标日真实值、目标日邻城浓度或实际未来气象；本轮没有 GAN，也未把原生成库硬接到新的小时特征上。
6. 分别汇报全部配对日期、与主轮 1033 日的交集、与旧 834 日的交集。每个集合中两情景使用相同日期和相同目标参考，不能跨集合直接计算提升。

## 全部配对样本范围

{markdown(table)}

## 每个历史折

{markdown(fold)}

## 固定五个日期

{markdown(focused)}

上述窗口为固定 ±5 天。2019-09-21 目标参考缺失，未计算偏移或编造参考峰值。窗口最大预测日期与事件匹配指标不是同一概念，完整事件见上级 events.csv。峰时误差只针对匹配事件，需结合漏报和误报判断。

## 与专利路线的关系

这一步先隔离输入时效问题，不构成专利方法已验证。前一轮的物化 GAN 库基于另一种信息条件，不能把本轮收益归因于 GAN 或物化约束。下一次若纳入完整方法，必须在相同小时输入上重新构建可追溯训练样本、生成与无生成对照，并保留相同独立评价规则。当前没有未来气象预报产品。

## 最高峰为什么仍然偏低：训练样本事后核查

{tailtext}

## 真实性与局限

- 所有小时输入时间戳在发布前；但“时间戳在过去”不等于该记录当时已公开。3 小时为假设，不能将获得更及时信息的收益包装成算法收益。
- 目标为小时档案聚合参考，不是已经认证的业务城市日均真值；数据来源和发布时效仍需核实。
- 重复使用历史开发年份，不能替代新锁定的独立测试。未读取外层测试或晚于 2021-02-21 的数值。
- 6 个模型本身重放差值为 {completion['replay_max_difference']}；针对目标与未来小时置空/改值的因果检查见 causality_checks.json。独立核验当前通过状态：{audit.get('passed','待核验')}；细节见上级 independent_verification.json。
- 相关交付：各相同日期集合_完整汇总.csv、全部逐折与合并指标.csv、最高峰_各折及合并.csv、固定五日_缺失参考不计算偏移.csv、两张图与图册 PDF。
'''
    (DEST/'短结论.md').write_text(text,encoding='utf-8')
    repair=ROOT/'outputs/forecast_repair_20261024';main=pd.read_csv(repair/'metrics.csv');x=main[(main.fold=='pooled')&(main.scope=='common')].groupby('arm').mean(numeric_only=True)
    a=x.loc['OLD_H_full'];b=x.loc['M_compact']
    summary=f'''# 2026-10-24 实验修复汇总

本日完成两项独立实验：先修复历史缺失导致的整天丢弃，再单独检验近期小时信息的作用。两项均为发布前历史信息预测，目标日真实湘潭、株洲 PM 不进入输入。

## 1. 预测主流程的覆盖与特征修复

42 个 HGB 拟合；复用 18 个冻结 GAN 库，0 个新 GAN。相同 834 日上，M_compact 整体/高值 RMSE 为 {a.rmse_all:.3f}/{a.rmse_high:.3f}→{b.rmse_all:.3f}/{b.rmse_high:.3f}；但误报和匹配峰时仍有退步，未通过完整替换判据。恢复了 199 个有参考值的可评日期，使 834 日增加到 1033 日；覆盖恢复不等于峰值已修复。物化 GAN 未取得经对照支持的增益，完整专利方法不能据此宣称有效。

[完整报告]({(repair/'report/本轮结论.md').as_posix()}) · [三页图册]({(repair/'report/预测实验修复_本轮图册.pdf').as_posix()}) · [共同日期误差图]({(repair/'report/01_共同834日_全部方案误差.png').as_posix()})

## 2. 输入时效的单独机制诊断

6 个 HGB 拟合，只有三城历史 PM 小时信息，固定模型、特征形式及成对训练日期；没有天气、GAN 或专利全流程。目标日 00:00 发布不变，将输入截止从发布前 24 小时改为假设可获得的发布前 3 小时。相同 {int(old.n)} 日上，整体/高值 RMSE 为 {old.rmse_all:.3f}/{old.rmse_high:.3f}→{new.rmse_all:.3f}/{new.rmse_high:.3f}；漏报 {old.n_missed_events:.0f}→{new.n_missed_events:.0f}，误报 {old.n_false_predicted_events:.0f}→{new.n_false_predicted_events:.0f}，匹配峰时 MAE {old.matched_peak_time_mae:.3f}→{new.matched_peak_time_mae:.3f} 天。

结果{support}，但 **3 小时发布缓冲与小时档案时区没有独立认证**，不直接作为最终方法的业务成绩。相同特征、不同截止时刻的收益属于信息条件变化，不能归功于 GAN、物化约束或新的算法创新。

最高峰仍明显低估：2018-12-01 参考 270.29、3 小时情景预测 116.34；2021-01-05 参考 185.33、预测 99.30；2020-12-28 比 24 小时情景退步。总体误差下降不能替代逐过程核查。

[机制诊断报告]({(DEST/'短结论.md').as_posix()}) · [两页图册]({(DEST/'输入时效机制诊断_图册.pdf').as_posix()}) · [配对误差与散点]({(DEST/'01_时效诊断_同样本散点与误差.png').as_posix()}) · [固定五日期]({(DEST/'02_时效诊断_固定五日期.png').as_posix()})

## 已修复与未解决

已修复不必要的完整窗口筛选，完成发布时点与输入截止约束、同日期比较、真实目标缺失保留、全部失败结果留档。未将同日估计混为未来预测，也没有对曲线事后平移。

仍需确认源数据预处理、小时发布可用性及聚合时区；历史验证年份已多次使用。部分峰值仍存在幅度或时序误差。两项实验均未接入实际未来气象预报，且不证明专利物化 GAN 的最终有效性。后续完整方法应在明确的信息可用条件下重新建立对照，不能直接沿用信息条件不同的生成样本。

## 极端峰值的补充解释（事后诊断）

{tailtext}
'''
    (ROOT/'20261024_实验修复汇总.md').write_text(summary,encoding='utf-8')
    print(json.dumps({'path':str(DEST),'paired_n':int(old.n),'changes_pct':changes,'hypothesis_supported':supported},ensure_ascii=False))

if __name__=='__main__':main()
