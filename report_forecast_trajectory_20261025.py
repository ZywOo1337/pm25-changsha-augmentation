"""Report every frozen trajectory arm and preserve unsuccessful peaks."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages

ROOT=Path(__file__).resolve().parent
S=ROOT/'outputs/forecast_trajectory_20261025';O=S/'report'
ORDER=['OLD_PM3h','PM_DAILY','PM_BLOCK6','PM_HOUR24','ENV_DAILY','ENV_BLOCK6']
NAMES=['前轮：直接日均（较多训练日）','配对对照：直接日均','PM历史：4个6小时段','PM历史：24个小时','加历史环境：直接日均','加历史环境：4个6小时段']
COLORS={'OLD_PM3h':'#929292','PM_DAILY':'#4c6577','PM_BLOCK6':'#897551','PM_HOUR24':'#157fa0','ENV_DAILY':'#b47854','ENV_BLOCK6':'#168879'}
ANCHORS=['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def read(p):return pd.read_csv(p,dtype={'fold':str},float_precision='round_trip')

def bootstrap(pred):
    """Post-hoc descriptive uncertainty, never used to choose or alter fits."""
    pivot=pred.pivot(index='date',columns='arm',values='predicted_pm25')
    g=pred[pred.arm=='ENV_BLOCK6'].sort_values('date');y=g.reference_pm25.to_numpy();p=pivot.reindex(g.date)
    rng=np.random.default_rng(20261025);groups=[np.flatnonzero(g.fold.to_numpy()==f) for f in ['2018','2019','2020']]
    masks={'all':np.isfinite(y),'high':np.isfinite(y)&(y>75),'ordinary':np.isfinite(y)&(y<=75)}
    draws={(b,k):[] for b in ['OLD_PM3h','PM_DAILY'] for k in masks}
    for _ in range(1000):
        ix=[]
        for group in groups:
            starts=rng.integers(0,len(group)-6,size=int(np.ceil(len(group)/7)))
            ix.extend(group[(starts[:,None]+np.arange(7)).ravel()[:len(group)]])
        ix=np.array(ix)
        for b,k in draws:
            keep=ix[masks[k][ix]&np.isfinite(p[b].to_numpy()[ix])&np.isfinite(p.ENV_BLOCK6.to_numpy()[ix])]
            if len(keep):
                yy=y[keep];a=p.ENV_BLOCK6.to_numpy()[keep];bb=p[b].to_numpy()[keep]
                draws[(b,k)].append(np.sqrt(np.mean((a-yy)**2))-np.sqrt(np.mean((bb-yy)**2)))
    return pd.DataFrame([dict(candidate='ENV_BLOCK6',baseline=b,group=k,delta_rmse_lo=np.quantile(v,.025),delta_rmse_hi=np.quantile(v,.975),
        repeats=len(v),block_days=7,posthoc=True,interpretation='descriptive reused-development uncertainty, not independent confirmation') for (b,k),v in draws.items()])

def table(m):
    keys=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
    lines=['|方案|整体RMSE|高值RMSE|普通日RMSE|漏报|误报|匹配峰时MAE/天|','|---|---:|---:|---:|---:|---:|---:|']
    for arm,name in zip(ORDER,NAMES):lines.append('|'+name+'|'+'|'.join(f'{m.loc[arm,k]:.3f}' for k in keys)+'|')
    return '\n'.join(lines)

def main():
    assert js(S/'completion.json')['completed']
    audit=js(S/'independent_verification.json');assert audit['passed']
    O.mkdir(exist_ok=True)
    pred=read(S/'predictions_full_calendar.csv');met=read(S/'metrics.csv');peaks=read(S/'fixed_five_peaks.csv')
    pooled=met[met.fold=='pooled'];full=pooled[pooled.scope=='all_available'].set_index('arm')
    complete=pooled[pooled.scope=='complete24'].set_index('arm')
    pooled.to_csv(O/'全部方案_三个样本范围.csv',index=False,encoding='utf-8-sig')
    met.to_csv(O/'全部方案_逐折及合并.csv',index=False,encoding='utf-8-sig')
    peaks.to_csv(O/'固定五日期_全部方案.csv',index=False,encoding='utf-8-sig')
    ci=bootstrap(pred);ci.to_csv(O/'事后七日块区间_不用于选模.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'path','savefig.dpi':300})
    figures=[]
    with PdfPages(O/'小时过程预测_本轮图册.pdf') as atlas:
        def save(fig,name):
            for ext in ['png','pdf','svg']:fig.savefig(O/f'{name}.{ext}',facecolor='white')
            atlas.savefig(fig);figures.append(name);plt.close(fig)
        fig,axs=plt.subplots(1,3,figsize=(12.2,4.9),sharey=True)
        for ax,key,title in zip(axs,['rmse_all','rmse_high','rmse_clean'],['(a) 整体误差','(b) 高值日误差','(c) 普通日误差']):
            for i,a in enumerate(ORDER):
                value=full.loc[a,key];ax.scatter(value,i,color=COLORS[a],s=44,marker='D' if i==0 else 'o')
                ax.annotate(f'{value:.2f}',(value,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=10)
            lo,hi=full[key].min(),full[key].max();span=max(hi-lo,.4)
            ax.set_xlim(lo-.25*span,hi+.65*span);ax.set_yticks(range(6));ax.set_ylim(5.5,-.6)
            ax.set_xlabel('RMSE / (μg·m⁻³)');ax.set_title(title,loc='left')
            ax.spines[['top','right']].set_visible(False);ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.15)
        axs[0].set_yticklabels(NAMES)
        fig.subplots_adjust(left=.28,right=.98,bottom=.22,top=.82,wspace=.28)
        fig.suptitle('相同1036个日期：日均预测与分段预测对照',y=.97,fontsize=14)
        fig.text(.54,.095,'新方案每折使用同一批完整24小时训练日；前轮训练日更多，另列参考。',ha='center',fontsize=9)
        fig.text(.54,.045,'seed 42；独立小时头；3小时污染物可用性是假设。ENV为历史代理输入，未施加软约束。',ha='center',fontsize=9)
        save(fig,'01_相同日期_全部方案误差')
        handles=[Line2D([],[],color='#202020',label='档案参考',lw=1.4)]
        for a,label in [('OLD_PM3h','前轮直接日均'),('PM_HOUR24','24小时预测后平均'),('ENV_BLOCK6','历史环境＋6小时分段')]:
            handles.append(Line2D([],[],color=COLORS[a],label=label,lw=1.3))
        ref=pred[pred.arm=='ENV_BLOCK6'].sort_values('date')
        fig,axs=plt.subplots(3,2,figsize=(11.5,9.7))
        for i,anchor in enumerate(ANCHORS):
            ax=axs.flat[i];q=pd.Timestamp(anchor);mask=pd.to_datetime(ref.date).between(q-pd.Timedelta(days=5),q+pd.Timedelta(days=5));g=ref[mask]
            for a in ['OLD_PM3h','PM_HOUR24','ENV_BLOCK6']:
                r=pred[(pred.arm==a)&pred.date.isin(g.date)].sort_values('date');ax.plot(pd.to_datetime(r.date),r.predicted_pm25,color=COLORS[a],lw=1.3)
            ax.plot(pd.to_datetime(g.date),g.reference_pm25,color='#202020',lw=1.4);ax.axvline(q,color='#aaa',ls=':',lw=.7)
            ax.set_title(f'({chr(97+i)}) {anchor}',loc='left');ax.set_ylim(bottom=0);ax.set_ylabel('PM₂.₅ / (μg·m⁻³)')
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=3));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.spines[['top','right']].set_visible(False)
            if anchor=='2019-09-21':ax.text(.04,.88,'当日参考缺失，不评价该峰',transform=ax.transAxes,fontsize=9)
        axs.flat[-1].axis('off');axs.flat[-1].legend(handles=handles,loc='upper left',frameon=False)
        axs.flat[-1].text(.02,.42,'五个日期固定展示；保留退步。\n日均曲线没有平移。\n窗口最高点日期不等于事件匹配指标。\n最大峰仍明显低估。',transform=axs.flat[-1].transAxes,va='top',linespacing=1.7,fontsize=10)
        fig.subplots_adjust(left=.09,right=.98,bottom=.09,top=.92,hspace=.43,wspace=.24)
        fig.suptitle('固定污染过程：参考与预测',fontsize=14)
        fig.text(.5,.03,'预测在目标日零点一次发出；不输入目标日真实浓度、气象或邻城观测。',ha='center',fontsize=10)
        save(fig,'02_固定五日期_预测对照')
        fig,axs=plt.subplots(1,3,figsize=(12,4.3),sharey=True)
        for ax,anchor in zip(axs,['2018-12-01','2021-01-05','2020-12-28']):
            r=ref[ref.date==anchor].iloc[0];fold=r.fold
            with np.load(S/f'fold_{fold}/predicted_hour_trajectories.npz',allow_pickle=False) as z:
                i=int(np.flatnonzero(z['dates']==anchor)[0]);h=np.arange(1,25)
                ax.plot(h,z['reference_hours'][i],color='#202020',lw=1.4)
                ax.plot(h,z['PM_HOUR24'][i],color=COLORS['PM_HOUR24'],lw=1.2)
                ax.step(np.arange(.5,25,1),np.r_[z['ENV_BLOCK6'][i],z['ENV_BLOCK6'][i,-1]],where='post',color=COLORS['ENV_BLOCK6'],lw=1.2)
            base=pred[(pred.arm=='OLD_PM3h')&(pred.date==anchor)].predicted_pm25.item();ax.axhline(base,color=COLORS['OLD_PM3h'],ls='--',lw=1)
            ax.set_title(anchor,loc='left');ax.set_xlim(.5,24.5);ax.set_xticks([1,6,12,18,24]);ax.set_xlabel('目标日小时结束时刻 / h')
            ax.spines[['top','right']].set_visible(False);ax.set_ylim(bottom=0)
        axs[0].set_ylabel('PM₂.₅ / (μg·m⁻³)')
        hour_handles=[
            Line2D([],[],color='#202020',label='档案小时参考',lw=1.4),
            Line2D([],[],color=COLORS['OLD_PM3h'],label='前轮日均预测（恒定线）',ls='--',lw=1),
            Line2D([],[],color=COLORS['PM_HOUR24'],label='逐小时预测',lw=1.2),
            Line2D([],[],color=COLORS['ENV_BLOCK6'],label='历史环境＋6小时分段预测',lw=1.2),
        ]
        fig.legend(handles=hour_handles,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.52,.07))
        fig.suptitle('未来24小时：上升与回落仍未准确复现',fontsize=14)
        fig.subplots_adjust(left=.07,right=.98,top=.82,bottom=.31,wspace=.18)
        fig.text(.52,.015,'所有小时均在零点预测；24表示次日零点。灰色虚线仅为前轮日均预测，不是小时预测。',ha='center',fontsize=9)
        save(fig,'03_未来小时过程_固定三例')
    p=full.loc['ENV_BLOCK6'];old=full.loc['OLD_PM3h'];paired=full.loc['PM_DAILY']
    lines=['# 小时过程预测实验：2026-10-25','',
      f'本轮102个HGB拟合已完成并核验。没有新GAN拟合，没有复用旧GAN库。所有结果来自预测发布前的历史输入；预测日实测值只用于训练监督与评价。',
      '', '## 主要结果','',
      f'历史环境＋6小时分段方案ENV_BLOCK6在相同1036日的整体RMSE为{p.rmse_all:.3f}、高值RMSE为{p.rmse_high:.3f}，前轮分别为{old.rmse_all:.3f}/{old.rmse_high:.3f}，下降{(1-p.rmse_all/old.rmse_all)*100:.2f}%/{(1-p.rmse_high/old.rmse_high)*100:.2f}%。漏报{old.n_missed_events:.0f}→{p.n_missed_events:.0f}、误报{old.n_false_predicted_events:.0f}→{p.n_false_predicted_events:.0f}、匹配峰时MAE{old.matched_peak_time_mae:.3f}→{p.matched_peak_time_mae:.3f}天。',
      f'但与同一批完整训练日的PM_DAILY相比，整体/高值改善只有{(1-p.rmse_all/paired.rmse_all)*100:.2f}%/{(1-p.rmse_high/paired.rmse_high)*100:.2f}%，误报从{paired.n_false_predicted_events:.0f}增至{p.n_false_predicted_events:.0f}。没有候选同时达到预先固定的所有采用条件。本轮保留候选，不替换为“已验证最终模型”。',
      '',table(full),'','## 完整24小时参考的904日敏感性结果','',table(complete),'',
      '冻结协议使用1036日为主判据，904日为完整小时参考敏感性分析，834日历史共同日期结果另列CSV。没有看完结果后变更采用判据。≥20小时参考未补造缺小时，预测仍恒定对全部24小时求均值；部分观测日的参考与完整24小时估计存在统计口径差异，故另列904日。','',
      '## 固定峰值','',
      '|日期|参考|前轮预测|ENV分段预测|前轮窗口偏移|ENV窗口偏移|','|---|---:|---:|---:|---:|---:|']
    for anchor in ANCHORS:
        a=peaks[(peaks.arm=='ENV_BLOCK6')&(peaks.anchor_date==anchor)].iloc[0];b=peaks[(peaks.arm=='OLD_PM3h')&(peaks.anchor_date==anchor)].iloc[0]
        fmt=lambda v:'—' if pd.isna(v) else f'{v:.2f}'
        lines.append('|'+anchor+'|'+'|'.join(fmt(v) for v in [a.reference_at_anchor,b.prediction_at_anchor,a.prediction_at_anchor,b.window_max_offset_from_anchor_days,a.window_max_offset_from_anchor_days])+'|')
    lines+=['','2018-12-01的±5天窗口最大预测日对齐，但预测约130、参考约270，仍低估约52%；这是日期上的局部改善，不能称该峰已修好。2021-01-05仍晚一天且峰日预测下降；2021-01-28峰日预测也下降。2019-09-21参考缺失，误差及偏移不评分。所有固定日期均展示。','',
      '## 方法与对照','',
      '1. 目标日00:00预测随后24小时，PM小时历史截止前一天21:00；3小时发布缓冲仍是假设，不等于已验证业务可用性。历史环境用D−2、D−3和D−8至D−2均值，保留24小时缓冲。',
      '2. 输入为同一套三城69个PM历史特征；ENV再加入DI、RI、NO₂、MDA8、BLH、WS、RH的21个历史特征。HGB配置固定，没有本轮搜索参数。',
      '3. 所有新模型训练日严格相同，三折772/1058/1352天，要求未来24小时训练标签完整。日均、4个6小时段、24个小时头使用相同父训练日，未来小时仅作为监督。前轮模型训练日较多，故另保留匹配训练日的PM_DAILY。',
      '4. 预测24小时各头后固定等权平均；6小时段预测固定重复6次。推理不查看目标小时是否缺失，也不按真实缺小时的位置挑选预测。独立小时头不是具有时序耦合的联合模型；日均条件期望与小时条件期望平均在理论上一致，收益来自有限模型的拟合方式。',
      '5. 保留全部5个新方案和前轮对照，单seed42的确定性HGB不伪装成三seed实验。训练、原始目标、未来信息屏蔽、所有102个模型预测和指标已独立核验。',
      '', '## 专利物化主线','',
      '本轮ENV仅为历史物化代理输入，未施加生成器软约束，不能把增益归功于物化GAN。过去DI与未来PM的跨时滞关系不能直接当成原文的同期关系强制约束。RI=日NO₂+MDA8不是守恒量；历史气象上游CTGAN拟合和日窗口仍未核清。',
      '旧GAN库的历史条件与当前3小时截止输入不同，故不复用。旧生成器、物化损失及验收记录保持不变。未来接入应在相同信息条件下重建联合生成与关闭约束对照；对生成的未来PM过程日均和同日生成环境计算约束，不能在推理中使用未来实测环境。也要检查GAN是否只是将相同历史输入对应的标签平滑。',
      '', '## 误差差值的不确定性','',
      '事后补充1000次折内7日移动块重采样，报告ENV_BLOCK6减去基线的RMSE差值95%描述区间。负值表示更低；仅描述已重复使用开发年份中的波动，不用于改模型、选方案或宣称独立统计验证。','',
      '|对照|组别|RMSE差值区间|','|---|---|---|']
    for r in ci.itertuples():lines.append(f'|{r.baseline}|{r.group}|[{r.delta_rmse_lo:.3f}, {r.delta_rmse_hi:.3f}]|')
    lines+=['', '## 文献与限度','',
      '[Ben Taieb与Hyndman，ICML 2014](https://proceedings.mlr.press/v32/taieb14.html)讨论独立多步与递归预测的偏差/估计方差取舍。',
      '[Du等，Atmospheric Research 2024](https://doi.org/10.1016/j.atmosres.2024.107459)的摘要描述独立多步污染预测，并使用气象与化学模式预报输入。本轮仅借鉴独立多步对照思路，没有这些未来预报产品，未声称复现该论文或提出新算法。全文访问受限，引用范围为可核实摘要。',
      '历史年份反复用于开发，尚非独立泛化评价。小时档案时区与发布时间仍待核实，档案聚合参考不是经认证官方日值。没有读取2021-02-21之后的数值，没有平移曲线、修改参考值或挑选有利seed。',
      '', '## 核验与文件','',f"独立核验：{audit['new_model_replays']}个模型、{audit['recomputed_daily_metric_groups']}组日指标、{audit['recomputed_hourly_metric_groups']}组小时指标；预测最大差值{audit['model_replay_max_difference']:.3g}。详细文件为上级independent_verification.json。",'全部结果和未通过项见上级metrics.csv、events.csv、adoption_decision.json。']
    (O/'本轮结论.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    receipt=dict(report_complete=True,figures=figures,models=102,new_GAN_fits=0,accepted_candidates=js(S/'adoption_decision.json')['accepted_candidates'],audit_passed=True)
    (O/'report_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(table(full))

if __name__=='__main__':main()
