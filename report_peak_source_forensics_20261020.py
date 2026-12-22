"""Report source evidence separately from the original estimation benchmark."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates as mdates

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/peak_source_forensics_20261020';REPORT=OUT/'report'
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def table(frame,formats=None):
    f=frame.copy()
    if formats:
        for c,fmt in formats.items():f[c]=f[c].map(lambda x:fmt.format(x) if pd.notna(x) else '不可用')
    return f.to_markdown(index=False)

def main():
    audit=js(OUT/'independent_verification.json');assert audit['passed'];REPORT.mkdir(exist_ok=True)
    with np.load(OUT/'source_arrays.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
    old=csv(ROOT/'outputs/oof_spatial_correction_20261019/all_daily_predictions.csv');old=old[old.arm=='C_oof_simplex'].copy()
    old.fold=old.fold.astype(str)
    sources=csv(OUT/'all_city_day_source_comparisons.csv');context=csv(OUT/'three_peak_source_context.csv')
    reconstructed=csv(OUT/'all_reconstructions.csv');means=csv(OUT/'reconstruction_three_seed_means.csv')
    strata=csv(OUT/'original_C_source_strata_means.csv');window=csv(OUT/'same_cohort_window_agreement.csv')
    peaks=['2018-12-01','2019-09-21','2021-01-05'];CITIES=['长沙','湘潭','株洲']
    # Explicit provenance sidecar; it does not overwrite or filter original targets.
    ledger=sources.copy();ledger['original_reference_kind']='provided_final_table_provenance_unknown'
    ledger['original_window_status']='unconfirmed';ledger['archive_hourly_source']='quotsoft CNEMC archive'
    ledger['archive_00_23_reference_supported']=ledger.coverage0>=20
    ledger['archive_06_next05_reference_supported']=ledger.coverage6>=20
    ledger['original_target_replaced']=False
    ledger.to_csv(OUT/'reference_quality_ledger.csv',index=False,encoding='utf-8-sig')
    yearrows=[];peakrows=[]
    for (seed,fold),g in old.groupby(['seed','fold']):
        er=g.predicted_pm25-g.observed_pm25;hi=g.observed_pm25>75
        peak=g.loc[g.observed_pm25.idxmax()];pred_peak=g.loc[g.predicted_pm25.idxmax()]
        yearrows.append(dict(seed=int(seed),fold=fold,n=len(g),n_high=int(hi.sum()),RMSE=float(np.sqrt(np.mean(er**2))),
            high_RMSE=float(np.sqrt(np.mean(er[hi]**2))),reference_peak_date=peak.date,reference_peak=float(peak.observed_pm25),
            prediction_at_reference_peak=float(peak.predicted_pm25),predicted_max_date=pred_peak.date,predicted_max=float(pred_peak.predicted_pm25)))
    year=pd.DataFrame(yearrows);year.to_csv(OUT/'unchanged_C_years_each_seed.csv',index=False)
    for day in peaks:
        g=old[old.date==day];c=context[context.date==day].set_index('city')
        peakrows.append(dict(日期=day,长沙原表=c.loc['长沙','original_PM25'],湘潭原表=c.loc['湘潭','original_PM25'],株洲原表=c.loc['株洲','original_PM25'],
            当前模型三seed均值=g.predicted_pm25.mean(),长沙档案小时数=int(c.loc['长沙','known_hours']),长沙已知小时均值=c.loc['长沙','known_mean']))
    peakframe=pd.DataFrame(peakrows);peakframe.to_csv(OUT/'peak_evidence_summary.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['SimSun','DejaVu Sans'],'font.size':10,
        'axes.unicode_minus':False,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in',
        'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42})
    colors=['#202020','#268b82','#cc7a34'];blue='#2875ad'
    fig,axes=plt.subplots(2,3,figsize=(10.5,6.0),sharey='row')
    for j,day in enumerate(peaks):
        daystamp=pd.Timestamp(day);start=daystamp-pd.Timedelta(days=4);end=daystamp+pd.Timedelta(days=4)
        g=old[(old.date>=str(start.date()))&(old.date<=str(end.date()))]
        av=g.groupby('date').agg(reference=('observed_pm25','first'),pred=('predicted_pm25','mean'),lo=('predicted_pm25','min'),hi=('predicted_pm25','max'))
        t=pd.to_datetime(av.index);ax=axes[0,j]
        ax.plot(t,av.reference,'o-',color=colors[0],lw=1.35,ms=3,label='长沙原表值')
        ax.plot(t,av.pred,'--',color=blue,lw=1.3,label='当前模型（三 seed 均值）');ax.fill_between(t,av.lo,av.hi,color=blue,alpha=.17)
        peers=sources[sources.city!='长沙'].groupby('date').original_PM25.mean().reindex(av.index)
        ax.plot(t,peers,':',color='#969696',lw=1.4,label='邻城原表均值')
        ax.axvline(daystamp,color='#d0d0d0',lw=.65,zorder=0);ax.set_title(f'({chr(97+j)}) {day}',loc='left',fontsize=11)
        ax.set_ylim(0,320);ax.set_xlim(start,end);ax.set_yticks([0,100,200,300]);ax.set_xticks([start,daystamp,end]);ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        row=peakframe.iloc[j];ax.text(.03,.94,f"原表 {row['长沙原表']:.1f}\n估计 {row['当前模型三seed均值']:.1f}",transform=ax.transAxes,va='top',fontsize=9)
        ii=int(np.where(a['dates']==day)[0][0]);ax2=axes[1,j]
        for c,city in enumerate(CITIES):
            # NaNs deliberately break lines across missing hours.
            vals=a['hourly'][ii,:,c,0];ax2.plot(range(24),vals,'o-',color=colors[c],lw=.95,ms=2.5,label=city)
        ax2.axhline(row['长沙原表'],color='#777777',ls='--',lw=.9,label='长沙原表日值')
        ax2.set_title(f"({chr(100+j)}) 当天小时档案：{row['长沙档案小时数']:.0f}/24 h",loc='left',fontsize=11)
        ax2.set_xlim(-.6,23.6);ax2.set_ylim(0,370);ax2.set_yticks([0,100,200,300]);ax2.set_xticks([0,6,12,18,23]);ax2.set_xlabel('小时（档案标注）')
        if j==1:ax2.text(.97,.88,'缺失时段留空',transform=ax2.transAxes,ha='right',fontsize=9,color='#666666')
    for ax in axes.flat:ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylabel(r'PM$_{2.5}$ / ($\mathrm{\mu g\,m^{-3}}$)');axes[1,0].set_ylabel(r'小时 PM$_{2.5}$ / ($\mathrm{\mu g\,m^{-3}}$)')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.51,1.0),ncol=3,frameon=False,fontsize=9)
    h,l=axes[1,0].get_legend_handles_labels();fig.legend(h,l,loc='lower center',bbox_to_anchor=(.51,.0),ncol=4,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.075,right=.985,top=.88,bottom=.13,hspace=.48,wspace=.17)
    for ext in ['png','pdf','svg']:fig.savefig(REPORT/f'三个峰值_模型与小时档案.{ext}',bbox_inches='tight')
    plt.close(fig)
    # New diagnostic benchmark uses archived targets and is not an accuracy update to old C.
    sub=reconstructed[reconstructed.evaluated & reconstructed.window.eq(0)].groupby('date').agg(ref=('archive_reference','first'),naive=('naive5h','first'),pred=('prediction','mean'))
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.55),gridspec_kw={'width_ratios':[1,1,1.17]})
    for j,col in enumerate(['naive','pred']):
        ax=axes[j];ax.scatter(sub.ref,sub[col],s=8,alpha=.3,color=blue,edgecolors='none');ax.plot([0,300],[0,300],'k--',lw=.9)
        ax.set_aspect('equal');ax.set_xlim(0,300);ax.set_ylim(0,300);ax.set_xticks([0,100,200,300]);ax.set_yticks([0,100,200,300])
        ax.set_xlabel(r'档案日均 / ($\mathrm{\mu g\,m^{-3}}$)');ax.set_title(['(a) 直接取 5 小时均值','(b) 模拟缺测重建'][j],loc='left',fontsize=10)
        metric=means[(means.window==0)&means.method.eq(['naive5h','prediction'][j])].iloc[0]
        ax.text(.05,.95,f"n = 878\nRMSE = {metric.rmse:.2f}",va='top',transform=ax.transAxes,fontsize=9)
    axes[0].set_ylabel(r'重建日均 / ($\mathrm{\mu g\,m^{-3}}$)')
    target=reconstructed[reconstructed.date.eq('2019-09-21')].sort_values(['window','seed']);ax=axes[2]
    for pos,row in enumerate(target.itertuples()):
        color=blue if row.window==0 else '#cc7a34'
        ax.errorbar(row.prediction,5-pos,xerr=[[row.prediction-row.lower95],[row.upper95-row.prediction]],fmt='o',ms=4,capsize=3,color=color,lw=1)
    ax.axvline(196.0421584685159,color='black',ls='--',lw=1);ax.text(192,5.35,'原表 196.0',ha='right',fontsize=9)
    ax.set_yticks(range(5,-1,-1),[f"{'00时窗' if r.window==0 else '06时窗'} · {r.seed}" for r in target.itertuples()],fontsize=8)
    ax.set_xlim(0,210);ax.set_ylim(-.6,5.8);ax.set_xticks([0,50,100,150,200]);ax.set_xlabel(r'重建日均 / ($\mathrm{\mu g\,m^{-3}}$)');ax.set_title('(c) 2019-09-21：无完整参考值',loc='left',fontsize=10)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.subplots_adjust(left=.06,right=.985,bottom=.19,top=.87,wspace=.55)
    for ext in ['png','pdf','svg']:fig.savefig(REPORT/f'模拟缺测重建_独立诊断.{ext}',bbox_inches='tight')
    plt.close(fig)
    target.to_csv(REPORT/'20190921_六次重建与区间.csv',index=False,encoding='utf-8-sig')
    # Keep every inferred unsupported date separate; never assign these as observed targets.
    recon_mean=reconstructed.groupby(['date','window']).agg(estimate=('prediction','mean'),seed_min=('prediction','min'),seed_max=('prediction','max'),lower_envelope=('lower95','min'),upper_envelope=('upper95','max')).reset_index()
    candidates=recon_mean.merge(sources[sources.city=='长沙'][['date','original_PM25','coverage0','coverage6']],on='date',validate='many_to_one')
    candidates=candidates[candidates.coverage0<20].copy();candidates['reference_kind']='model_estimate_not_observation';candidates['overwrite_original']=False
    candidates.to_csv(OUT/'CS_unsupported_day_estimates_NOT_OBSERVATIONS.csv',index=False,encoding='utf-8-sig')
    ysummary=year.groupby('fold')[['n','n_high','RMSE','high_RMSE']].mean().reset_index()
    m=means[['window','method','n','n_high','rmse','rmse_high','coverage']].copy()
    cswindow=window[window.city=='长沙'][['period','window','n','MAE','RMSE']]
    text=f'''# 峰值差异与数据来源核查

三组峰值的证据不同：2018、2021 年的峰日三城同步高值，长沙有完整小时档案；2019-09-21 三城原表相互偏离，公开档案只有 5 个小时。原表处理流程和该日目标来源仍无法确认。现有证据支持“数据处理问题值得重点核查”，尚不足以确认 196.04 是错误值。

## 1. 为什么另外两个峰值容易拟合

{table(peakframe, {c:'{:.2f}' for c in ['长沙原表','湘潭原表','株洲原表','当前模型三seed均值','长沙已知小时均值']})}

当前模型使用当天邻城信息，因此区域同步升高时有直接的浓度依据。2019-09-21 长沙原表为 196.04，湘潭为 15.58、株洲为 126.07；长沙已见的 5 个小时仅为 24、27、33、39、48 这一量级（逐小时准确值见原始数组与下表）。三城同步信号不足以支持长沙的孤立尖峰。这是可观测信息差异，不能据此推断整个 2019 年都拟合不好。

原模型各历史年度成绩（所有日期保留，三 seed 指标均值）：

{table(ysummary, {'RMSE':'{:.3f}','high_RMSE':'{:.3f}'})}

![三个峰值](三个峰值_模型与小时档案.png)

图中上排为原表参考值、原模型预测和邻城原表均值；蓝色浅带表示三个 seed 范围。下排为独立小时档案，缺失小时不连线。上下排窗口口径尚未证实一致。

## 2. 误差与来源质量有关，但不能删点报喜

{table(strata[['group','n','n_high','rmse','rmse_high','sse_fraction']], {'rmse':'{:.3f}','rmse_high':'{:.3f}','sse_fraction':'{:.2%}'})}

51 个档案不足 20 小时的日子占 1089 天的 4.68%，贡献约 40.04% 平方误差。完整档案组 RMSE 6.59、缺档组 24.31，说明误差集中在缺档组；但缺档可能与真实污染条件相关，分组不能建立因果关系。全体成绩仍为 8.31，高值日 18.34，没有把分组成绩当作整体提升。

on_grid/off_grid 只是最终数值是否接近“整数除以 1—24”的描述性标记，不是插补标签。城市聚合、四舍五入等也能产生该现象。它未作为训练特征、权重或删除条件。

## 3. 新完成的实验：模拟只剩 5 小时

固定可用小时为 00、01、02、03、16，取三城 PM₂.₅、PM₁₀ 与这些小时内的变化量；完全不读取其余小时作为模型输入。用档案较完整日期的日均作重建参考。原表 PM₂.₅ 从未用于该模型训练或校准。此任务中，部分目标时窗的小时 PM₂.₅ 是合法的重建输入；因此它是缺测重建实验，不能与不使用长沙当天 PM₂.₅ 的原估计任务直接比较。

18 次拟合 = 三年度 × 三 seed × 两种固定时窗。每折用更早资料拟合、随后 180 个日历日校准区间、再评估后续年度；使用同一 878 日可核对样本。00 时窗指当天 00—23 时，06 时窗指当天 06 时至次日 05 时，后者仅作窗口敏感性分析。均值要求至少 20 个非负有效小时，缺测后的小时均值仍可能偏离真正完整 24 小时平均。

{table(m, {'rmse':'{:.3f}','rmse_high':'{:.3f}','coverage':'{:.2%}'})}

00 时窗的整体 RMSE 由 10.26 降至 6.39，高值日由 21.56 降至 13.39。这只证明重建方法在上述历史样本上优于直接取 5 小时均值。878 日区间覆盖率三 seed 平均 95.63%；2018 折 06 时窗覆盖率只有约 91%—93%。时间依赖、分布改变和非随机缺失使区间不具备对特殊缺失日的覆盖保证。

![模拟缺测](模拟缺测重建_独立诊断.png)

散点图(b)显示三 seed 预测均值，标注 RMSE 是三 seed 各自 RMSE 的均值。图(c)为各模型经历史校准得到的名义 95% 区间；不把不同 seed 区间的并集解释为新的概率区间。

## 4. 2019-09-21 的重建证据

{table(target[['seed','window','prediction','lower95','upper95','naive5h','original_table_reference']], {c:'{:.2f}' for c in ['prediction','lower95','upper95','naive5h','original_table_reference']})}

六次重建集中在 35—37 附近，原表 196.04 都落在这些模型区间之外。但是该日档案不足，不能计算重建对真实日均的误差，也不能据此宣布原表错了。两种时窗都未支持原表尖峰，亦没有选择有利时窗或 seed。

若额外假定原表是当天 00—23 时的等权 24 小时平均，则已知 5 小时均值 34.2，要得到 196.04，剩余 19 小时平均需为 **238.63**。这是假设下的算术要求，不是实际测得的浓度；原表实际聚合方式未知，不能将此算式当作证伪。

2018-12-01 虽然 PM₂.₅ 有 24 小时，长沙 PM₁₀ 在固定的 5 个输入小时缺失，因此按预定输入完整性规则没有输出该日重建值，未临时填补。2021-01-05 三 seed 的 00 时窗重建为 155.82—160.62，对档案参考 184.21 仍偏低；06 时窗约 168.08—169.95，对档案参考 187.71 亦偏低。新方法仍存在峰值低估，没有解决所有高值问题。

## 5. 日均窗口确有待确认之处

在同时有两种窗口资料的相同日期上比较，而非分别挑样本：

{table(cswindow, {'MAE':'{:.3f}','RMSE':'{:.3f}'})}

长沙历史评估段中，06 时窗与最终表的 MAE 为 0.93，00 时窗为 5.08；2018 年前资料也呈同方向差异。这加强了“聚合窗口/时间标签不一致”的线索，但原表可能使用不同站点与城市聚合规则，不能反推确切预处理流程，更不能直接平移预测曲线。2019-09-21 的两种窗口都缺少足够记录，无法用窗口变换恢复该日真值。

## 6. 本轮落实的改动与边界

- 已建立 `reference_quality_ledger.csv`，逐日分开保存原表值、小时覆盖、两个窗口的档案均值、窗口未确认状态；原表值不覆盖。
- 已完成可复现的缺测重建及历史区间校准。缺档日估计另存为 `CS_unsupported_day_estimates_NOT_OBSERVATIONS.csv`，明确标记为模型估计，禁止冒充观测标签。
- 18 个模型独立逐树回放误差为 {audit['max_forward_error']:.1f}；{audit['raw_archives_independently_reparsed']} 个原始档案重新解析，{audit['frozen_source_hashes_unchanged']} 个冻结来源文件哈希一致。审计没有重新拟合。
- 本轮未新增 GAN。既有 GAN 与物化约束结果未改；重建分支只使用非负输出和 PM₁₀ 辅助信息。未把部分时段 PM₁₀ 强行作为日均 PM₂.₅ 上限。NO₂+MDA8 仍是窗口未完全一致的代理指标，不作为严格守恒式。
- 数值访问上限 2021-02-21，未进入之后的内部验证或外层测试。历史年份已反复使用，本轮是开发诊断，非盲测。

现阶段可以确认：区域性峰值可拟合，少数来源不清的孤立参考值仍无法可靠估计；单纯增加 GAN 或继续把这些点加权，并不能补回缺失的信息。当前主模型没有被替换，196.04 仍保留在正式误差统计中。修复了来源混用的分析流程，尚未证实或修正该点的原始数据错误。

资料：[公开档案字段及缺失说明](https://quotsoft.net/air/)。该站说明 PM2.5 是小时均值，PM2.5_24h 是另一字段；抓取档案缺失也可能由采集故障造成，不能等同于原监测记录不存在。[PM₂.₅/PM₁₀ 粒径定义](https://www.epa.gov/pmcourse/what-particle-pollution)。
'''
    # Insert exact source hour values instead of a hand-written approximation.
    ii=int(np.where(a['dates']=='2019-09-21')[0][0]);v=a['hourly'][ii,:,0,0];vals='、'.join(f'{x:g}' for x in v[np.isfinite(v)])
    text=text.replace('24、27、33、39、48 这一量级（逐小时准确值见原始数组与下表）',f'{vals}（按档案小时顺序）')
    (REPORT/'本轮结论.md').write_text(text,encoding='utf-8')
    summary=dict(completed=True,diagnostic_tree_fits=18,original_C_unchanged=True,original_targets_replaced=0,
        masked_complete_eval_days=878,full_original_eval_days=1089,source_audit_passed=True,
        figure_paths=[str((REPORT/'三个峰值_模型与小时档案.png').resolve()),str((REPORT/'模拟缺测重建_独立诊断.png').resolve())],
        original_peak_error_solved=False,reference_error_proven=False,new_model_estimates_are_observations=False)
    (REPORT/'交付核验.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(peakframe.to_string(index=False));print(ysummary.to_string(index=False));print(str(REPORT.resolve()))

if __name__=='__main__':main()
