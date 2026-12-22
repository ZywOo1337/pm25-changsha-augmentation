"""All frozen structural arms, including timing and detection regressions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import forecast_retention_20261026 as d

OUT=d.OUT/'report'
ORDER=['OLD_PM3h','PM_DAILY','ENV_BLOCK6','PERSIST_6h','RATIO_RAW','RATIO_SHAPE','LINEAR_ARX']
NAMES={'OLD_PM3h':'10月24日：直接日均','PM_DAILY':'同训练日：直接日均','ENV_BLOCK6':'10月25日：环境＋分段','PERSIST_6h':'最近6小时浓度保持','RATIO_RAW':'保持率：原始特征','RATIO_SHAPE':'保持率：归一化形状','LINEAR_ARX':'线性ARX对照'}
COLOR={'OLD_PM3h':'#939393','PM_DAILY':'#526c85','ENV_BLOCK6':'#a97648','PERSIST_6h':'#a78d9a','RATIO_RAW':'#8c815b','RATIO_SHAPE':'#087f8c','LINEAR_ARX':'#6e84a1'}

def read(name):return pd.read_csv(d.OUT/name,dtype={'fold':str},float_precision='round_trip')
def table(m):
    lines=['|方案|整体RMSE|高值RMSE|普通日RMSE|漏报|误报|峰时MAE/天|','|---|---:|---:|---:|---:|---:|---:|']
    for arm in ORDER:
        r=m.loc[arm];lines.append(f'|{NAMES[arm]}|{r.rmse_all:.3f}|{r.rmse_high:.3f}|{r.rmse_clean:.3f}|{r.n_missed_events:.0f}|{r.n_false_predicted_events:.0f}|{r.matched_peak_time_mae:.3f}|')
    return '\n'.join(lines)

def intervals(pred):
    candidate='RATIO_SHAPE';g=pred[pred.arm==candidate].sort_values('date');p=pred.pivot(index='date',columns='arm',values='predicted_pm25').reindex(g.date)
    y=g.reference_pm25.to_numpy();groups=[np.flatnonzero(g.fold.to_numpy()==f) for f in ['2018','2019','2020']]
    rng=np.random.default_rng(20261026);masks={'all':np.isfinite(y),'high':np.isfinite(y)&(y>75),'ordinary':np.isfinite(y)&(y<=75)}
    draws={(b,s):[] for b in ['ENV_BLOCK6','PM_DAILY','OLD_PM3h'] for s in masks}
    for _ in range(1000):
        ix=np.concatenate([v[(rng.integers(0,len(v)-6,size=int(np.ceil(len(v)/7)))[:,None]+np.arange(7)).ravel()[:len(v)]] for v in groups])
        for (b,s),values in draws.items():
            keep=ix[masks[s][ix]&np.isfinite(p[candidate].to_numpy()[ix])&np.isfinite(p[b].to_numpy()[ix])]
            err=p[candidate].to_numpy()[keep]-y[keep];base=p[b].to_numpy()[keep]-y[keep]
            values.append(np.sqrt(np.mean(err**2))-np.sqrt(np.mean(base**2)))
    return pd.DataFrame([dict(candidate=candidate,baseline=b,group=s,lo=np.quantile(v,.025),hi=np.quantile(v,.975),posthoc=True,repeats=1000,block_days=7) for (b,s),v in draws.items()])

def detection_diagnostic(pred,events):
    rows=[];events=events[(events.fold=='pooled')&(events.scope=='all_available')]
    for arm in ['ENV_BLOCK6','RATIO_SHAPE','RATIO_RAW','LINEAR_ARX']:
        g=pred[(pred.arm==arm)&pred.evaluable].copy();g['day']=pd.to_datetime(g.date)
        high=g.reference_pm25>75;err=g.predicted_pm25-g.reference_pm25;miss=events[(events.arm==arm)&~events.matched]
        competing=0
        for row in miss.itertuples():
            lo=max(pd.Timestamp(row.observed_start)-pd.Timedelta(days=1),pd.Timestamp(row.segment_start))
            hi=min(pd.Timestamp(row.observed_end)+pd.Timedelta(days=1),pd.Timestamp(row.segment_end))
            competing+=bool((g[g.day.between(lo,hi)].predicted_pm25>75).any())
        rows.append(dict(arm=arm,n=len(g),n_high_days=int(high.sum()),missed_high_days=int((high&(g.predicted_pm25<=75)).sum()),false_high_days=int((~high&(g.predicted_pm25>75)).sum()),missed_events=len(miss),missed_events_with_nearby_exceedance=competing,missed_events_without_nearby_exceedance=len(miss)-competing,high_bias=float(err[high].mean()),high_mae=float(err[high].abs().mean())))
    return pd.DataFrame(rows)

def main():
    audit=json.loads((d.OUT/'independent_verification.json').read_text(encoding='utf-8'));assert audit['passed']
    OUT.mkdir(exist_ok=True);pred=read('predictions_full_calendar.csv');met=read('metrics.csv');peaks=read('fixed_five_peaks.csv')
    detection=detection_diagnostic(pred,read('events.csv'))
    detection.to_csv(OUT/'posthoc_day_event_detection.csv',index=False,encoding='utf-8-sig')
    pooled=met[met.fold=='pooled'];m=pooled[pooled.scope=='all_available'].set_index('arm');c=pooled[pooled.scope=='complete24'].set_index('arm')
    ci=intervals(pred);ci.to_csv(OUT/'事后七日块区间_不用于选模.csv',index=False,encoding='utf-8-sig')
    pooled.to_csv(OUT/'全方案_三种评价范围.csv',index=False,encoding='utf-8-sig');peaks.to_csv(OUT/'固定日期_全部方案.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path','savefig.dpi':300})
    figs=[]
    with PdfPages(OUT/'保持率实验_真实结果图册.pdf') as pdf:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',facecolor='white')
            pdf.savefig(fig);figs.append(name);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(11.5,4.5),sharey=True)
        for ax,key,title in zip(axs,['rmse_all','rmse_high','rmse_clean'],['(a) 整体','(b) 高值日（>75）','(c) 普通日（≤75）']):
            for i,arm in enumerate(ORDER):
                v=m.loc[arm,key];ax.scatter(v,i,s=35,color=COLOR[arm]);ax.annotate(f'{v:.2f}',(v,i),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
            lo,hi=m.loc[ORDER,key].min(),m.loc[ORDER,key].max();span=hi-lo
            ax.set_xlim(lo-.13*span,hi+.35*span);ax.set_yticks(range(len(ORDER)));ax.set_ylim(len(ORDER)-.5,-.6);ax.set_title(title,loc='left');ax.set_xlabel('RMSE / (μg·m⁻³)')
            ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.14)
        axs[0].set_yticklabels([NAMES[a] for a in ORDER]);fig.subplots_adjust(left=.23,right=.98,bottom=.21,top=.82,wspace=.22)
        fig.suptitle('相同1036日：浓度误差与结构对照',fontsize=14)
        fig.text(.57,.08,'保持率方案改善高值幅度，但漏报和峰时偏差增加；没有方案通过采用条件。',ha='center',fontsize=9)
        fig.text(.57,.025,'seed 42；前轮直接日均训练日更多，其余拟合方案使用同一批完整24小时训练日。',ha='center',fontsize=9)
        save(fig,'01_全方案_浓度误差')
        arms=['ENV_BLOCK6','RATIO_SHAPE','LINEAR_ARX'];fig,axs=plt.subplots(1,3,figsize=(10.6,3.8))
        for ax,arm,label in zip(axs,arms,'abc'):
            g=pred[(pred.arm==arm)&pred.evaluable];low=g.reference_pm25<=75
            ax.scatter(g.reference_pm25[low],g.predicted_pm25[low],s=5,c='#acb0b4',alpha=.5,rasterized=True)
            ax.scatter(g.reference_pm25[~low],g.predicted_pm25[~low],s=13,facecolors='none',edgecolors=COLOR[arm],linewidths=.7)
            ax.plot([0,300],[0,300],'--',color='#555',lw=.8);ax.set(xlim=(0,300),ylim=(0,300),aspect='equal',xlabel='档案参考 / (μg·m⁻³)')
            ax.set_xticks([0,75,150,225,300]);ax.set_yticks([0,75,150,225,300]);ax.set_title(f'({label}) {NAMES[arm]}',loc='left',fontsize=10)
            ax.text(.05,.95,f'RMSE = {m.loc[arm,"rmse_all"]:.2f}\n高值RMSE = {m.loc[arm,"rmse_high"]:.2f}',transform=ax.transAxes,va='top',fontsize=9)
            ax.spines[['top','right']].set_visible(False)
        axs[0].set_ylabel('预测 / (μg·m⁻³)');fig.subplots_adjust(left=.07,right=.98,bottom=.19,top=.88,wspace=.25)
        fig.text(.52,.035,'三图使用相同1036个日期；空心点为参考>75 μg·m⁻³。时间与漏报退步另表报告。',ha='center',fontsize=9)
        save(fig,'02_相同日期_参考预测散点')
        fig,axs=plt.subplots(3,2,figsize=(10.6,8.9));ref=pred[pred.arm=='RATIO_SHAPE'].sort_values('date')
        for i,anchor in enumerate(d.prior.rec.ANCHORS):
            ax=axs.flat[i];q=pd.Timestamp(anchor);lo=str((q-pd.Timedelta(days=5)).date());hi=str((q+pd.Timedelta(days=5)).date());g=ref[ref.date.between(lo,hi)]
            ax.plot(pd.to_datetime(g.date),g.reference_pm25,c='#222',lw=1.4)
            for arm in ['ENV_BLOCK6','RATIO_SHAPE','LINEAR_ARX']:
                z=pred[(pred.arm==arm)&pred.date.between(lo,hi)].sort_values('date');ax.plot(pd.to_datetime(z.date),z.predicted_pm25,c=COLOR[arm],lw=1.2,ls='--' if arm=='LINEAR_ARX' else '-')
            ax.axvline(q,c='#aaa',lw=.7,ls=':');ax.set_title(f'({chr(97+i)}) {anchor}',loc='left');ax.set_ylim(bottom=0);ax.set_ylabel('PM₂.₅ / (μg·m⁻³)')
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'));ax.spines[['top','right']].set_visible(False)
            if anchor=='2019-09-21':ax.text(.03,.9,'参考缺失，不评价该峰',transform=ax.transAxes,fontsize=9)
        axs.flat[-1].axis('off');handles=[Line2D([],[],color='#222',lw=1.4,label='档案参考')]+[Line2D([],[],color=COLOR[a],lw=1.2,ls='--' if a=='LINEAR_ARX' else '-',label=NAMES[a]) for a in ['ENV_BLOCK6','RATIO_SHAPE','LINEAR_ARX']]
        axs.flat[-1].legend(handles=handles,loc='upper left',frameon=False)
        axs.flat[-1].text(.02,.42,'固定五个过程，全部保留。\n2018年峰值幅度改善，仍低估。\n2021年1月5日仍滞后。\n没有平移曲线或补造参考。',transform=axs.flat[-1].transAxes,va='top',linespacing=1.8,fontsize=10)
        fig.subplots_adjust(left=.09,right=.98,bottom=.08,top=.92,hspace=.46,wspace=.24);fig.suptitle('固定污染过程：改善与退步同时展示',fontsize=14)
        fig.text(.53,.02,'D00预测未来24小时；不输入目标日实测值。3小时PM发布缓冲仍是假设。',ha='center',fontsize=9)
        save(fig,'03_固定五过程_真实对照')
    r,b=m.loc['RATIO_SHAPE'],m.loc['ENV_BLOCK6'];lines=['# 浓度保持率结构实验：2026-10-26','',
      '已完成24个HGB及3个多输出Ridge拟合，并独立核验。全部使用发布前数据，不读取2021-02-21之后的数值。本实验与同日紧凑联合片段GAN实验分别记录，不能跨输入和训练子群归因。','',
      f'保持率＋归一化形状方案在相同1036日，整体/高值RMSE由{b.rmse_all:.3f}/{b.rmse_high:.3f}降至{r.rmse_all:.3f}/{r.rmse_high:.3f}，下降{100*(1-r.rmse_all/b.rmse_all):.2f}%/{100*(1-r.rmse_high/b.rmse_high):.2f}%。但普通日由{b.rmse_clean:.3f}升至{r.rmse_clean:.3f}，漏报{b.n_missed_events:.0f}→{r.n_missed_events:.0f}、误报{b.n_false_predicted_events:.0f}→{r.n_false_predicted_events:.0f}、匹配峰时MAE{b.matched_peak_time_mae:.3f}→{r.matched_peak_time_mae:.3f}天。没有候选通过冻结采用条件。','',table(m),'',
      '## 高值日识别与完整过程识别','',
      '1036日中117日参考>75。保持率形状方案把逐日漏检从46日减到37日，但普通日误判从41日增到56日。它增强了高值敏感性，也带来更多错误高报。过程漏报11→16是另一指标：固定规则将真实和预测超阈值过程一对一匹配，持续错误或把相邻事件连成一段均会影响匹配。16个未匹配真实过程中，5个在邻近窗口其实已有预测超阈值，只是没有独立匹配过程；前轮为2个。逐日识别改善不能替代完整过程改善。该分解是事后解释，不用于改阈值或选模型。','',
      '## 为什么改变结构','',
      '训练中最近6小时初态≥200的日期各折仅4/6/6个，且多数随后回落；这些训练队列互相嵌套，不能相加。2018折≥150仅19天，少于HGB默认每叶20样本。分段常数模型在极高状态下支持不足，可能加重幅度压缩，但boosting预测并不受训练标签凸包严格约束。训练期诊断详见 diagnostics/forecast_structure_20261026/训练期结构诊断.md。','',
      '新结构为未来6小时均值 B_j=A×r_j(X)。A仅来自发布前最近6小时浓度，缺失时按冻结规则回退，且下限为5。RATIO_RAW使用原90特征；RATIO_SHAPE将PM浓度量纲特征除以A，保留计数、观测年龄和历史环境。保持率训练权重为A²/训练A²均值：A²(r−Y/A)²=(Ar−Y)²，因而对应原浓度平方损失，并非额外给高污染误差加权。固定L2数值尺度不具有完全重参数不变性。','',
      '线性ARX为训练期中位数插补＋缺失指示＋标准化＋固定alpha=100的Ridge，同时预测四段。它检验线性外推能力；不是论文原创算法或参数搜索。所有拟合使用与10月25日完全相同的772/1058/1352个训练日期，预测固定对四段等权平均，不查看参考缺小时位置。单seed42确定性拟合，没有伪装成三次独立实验。','',
      '## 固定峰及未解决的问题','',
      '|日期|参考|10月25日分段|保持率形状|前轮窗口偏移/天|保持率窗口偏移/天|','|---|---:|---:|---:|---:|---:|']
    for anchor in d.prior.rec.ANCHORS:
        z=peaks[(peaks.arm=='RATIO_SHAPE')&(peaks.anchor_date==anchor)].iloc[0];old=peaks[(peaks.arm=='ENV_BLOCK6')&(peaks.anchor_date==anchor)].iloc[0]
        fmt=lambda a:'—' if pd.isna(a) else f'{a:.2f}'
        lines.append('|'+anchor+'|'+'|'.join(fmt(v) for v in [z.reference_at_anchor,old.prediction_at_anchor,z.prediction_at_anchor,old.window_max_offset_from_anchor_days,z.window_max_offset_from_anchor_days])+'|')
    lines+=['','2018峰日仍对齐、幅度从129.89到186.26，参考270.29，仍低估约31%。2021-01-05预测反而95.76→91.12，仍滞后一天；2020-12-28峰日幅度接近，但窗口最大预测晚一天。不能把少数幅度改善称为峰值时间问题已解决。漏报事件增多也意味着只看成功匹配事件的时间指标有选择性，需同时看漏报。','',
      '## 完整24小时参考904日敏感性','',table(c),'',
      '1036日主范围包含至少20小时参考，904日要求完整24小时参考，834日为历史共同日期，分别列CSV。所有未知参考日期仍可预测，不补造后评分。','',
      '## 事后不确定性诊断','',
      '1000次折内7日移动块重采样，仅作描述，未用于选方案或调参。表为保持率形状减基线的RMSE差值95%区间，负值更低。历史年份已反复使用，不能称独立泛化验证。','',
      '|对照|组别|区间|','|---|---|---|']
    for row in ci.itertuples():lines.append(f'|{row.baseline}|{row.group}|[{row.lo:.3f}, {row.hi:.3f}]|')
    lines+=['','## 物化主线与边界','',
      '本结构实验保留历史DI/RI输入，但没有新GAN或生成器物化软约束，增益不能归因于物化GAN。同日另建联合历史＋未来片段生成试验，重新生成X与Y，在生成的未来同日状态计算DI/RI约束，和关闭约束/真实重复对照；其输入维度及训练子群不同，须独立报告。','',
      'RI=日NO₂+MDA8只是混合统计口径的代理；历史气象上游CTGAN范围、小时档案时区和3小时发布延迟未核实，尚非业务部署评估。原同日估计低误差不作为提前预测成果。','',
      '[Ben Taieb与Hyndman（ICML 2014）](https://proceedings.mlr.press/v32/taieb14.html)研究线性预测与非线性多步修正的偏差/方差取舍。本轮仅参考保留线性对照的原则，不声称复现其递归加boosting算法。','',
      '所有保存模型、特征、时间边界、插补统计和指标以独立核验为准，见上级 independent_verification.json。所有失败项见 adoption_decision.json。']
    (OUT/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'report_receipt.json').write_text(json.dumps(dict(report_complete=True,figures=figs,independent_audit_passed=True,accepted_candidates=[],new_HGB_fits=24,new_multioutput_Ridge_fits=3,peak_problem_solved=False),ensure_ascii=False,indent=2),encoding='utf-8')
    print(table(m))

if __name__=='__main__':main()
