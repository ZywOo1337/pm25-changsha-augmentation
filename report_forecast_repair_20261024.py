"""Report a frozen causal forecast experiment; never fit models or load raw future data."""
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
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs/forecast_repair_20261024'
OLD = ROOT / 'outputs/forecast_daily_pilot_20261022'
DEST = OUT / 'report'
ARMS = ['M_native','M_process','M_compact','M_poll','G_no_cov','G_phys','D_no_cov','D_phys','S_no_cov','S_phys']
LABELS = {'OLD_P_last':'旧持久性预测','OLD_H_full':'旧完整历史 HGB','M_native':'M_native 缺失值原生处理',
          'M_process':'M_process 全量过程特征','M_compact':'M_compact 精简过程特征','M_poll':'M_poll 仅污染物历史',
          'G_no_cov':'G_no_cov 无协方差约束 GAN','G_phys':'G_phys 物化约束 GAN',
          'D_no_cov':'D_no_cov 匹配真实重复','D_phys':'D_phys 匹配真实重复',
          'S_no_cov':'S_no_cov 父样本标签均值','S_phys':'S_phys 父样本标签均值'}
COL = {'reference':'#242424','OLD_H_full':'#929292','M_compact':'#007C83','G_phys':'#CC6E25'}
KEYS = ['n','n_high','n_clean','rmse_all','rmse_high','rmse_clean','mae','bias','r2',
        'n_observed_events','n_matched_events','n_missed_events','n_false_predicted_events',
        'matched_peak_time_mae','event_peak_amplitude_rmse','on_time_fraction']
FOCUS = ['2018-12-01','2019-09-21','2021-01-05','2020-12-28','2021-01-28']

def js(p): return json.loads(p.read_text(encoding='utf-8'))
def write_json(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def save(fig,name,pdf):
    for ext in ['png','pdf','svg']:
        fig.savefig(DEST/f'{name}.{ext}',dpi=300,facecolor='white')
    pdf.savefig(fig,facecolor='white');plt.close(fig)
def csv(frame,name): frame.to_csv(DEST/name,index=False,encoding='utf-8-sig')
def markdown(frame):
    headers=list(frame.columns);lines=['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']
    for row in frame.itertuples(index=False,name=None):
        lines.append('| '+' | '.join(f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v) for v in row)+' |')
    return '\n'.join(lines)
def boolean(v): return bool(v)

def main():
    assert js(OUT/'completion.json')['completed']
    DEST.mkdir(exist_ok=True)
    protocol=js(OUT/'protocol_before_training.json')
    m=pd.read_csv(OUT/'metrics.csv',dtype={'fold':str},float_precision='round_trip')
    p=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old=pd.read_csv(OLD/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    old=old[old.arm.isin(['H_full','P_last'])].copy();old['arm']='OLD_'+old.arm
    combined=pd.concat([p,old],ignore_index=True)
    combined['date']=pd.to_datetime(combined.date)
    assert combined.date.max()<=pd.Timestamp('2021-02-21')
    # Reference dates/values must agree across every arm and seed on the same fold/date.
    spread=combined.groupby(['fold','date']).reference_pm25.agg(['min','max'])
    assert np.nanmax(abs(spread['max']-spread['min']))==0
    pooled=m[m.fold=='pooled'].copy()
    avg=pooled.groupby(['scope','arm'])[KEYS].mean().reset_index()
    std=pooled.groupby(['scope','arm'])[KEYS[3:]].std(ddof=0).reset_index()
    csv(avg,'全部方案_三seed均值.csv');csv(std,'全部方案_seed标准差.csv')
    csv(pooled,'全部方案_逐seed指标.csv')
    csv(m[m.fold!='pooled'],'逐折逐seed指标.csv')
    common=avg[avg.scope=='common'].set_index('arm')
    full=avg[avg.scope=='all_available'].set_index('arm')
    base=common.loc['OLD_H_full']
    qualifications={r:[js(OLD/f'fold_{fold}'/f'seed_{seed}'/r/'qualification.json')['qualified']
                     for fold,*_ in protocol['folds'] for seed in protocol['seeds']]
                    for r in ['no_cov','phys']}
    foldhigh=m[(m.scope=='common')&(m.fold!='pooled')].groupby(['arm','fold']).rmse_high.mean().unstack('fold')
    def gates(arm):
        z=common.loc[arm]
        return {'all_rmse_at_least_2pct_better':boolean(z.rmse_all<=base.rmse_all*.98),
                'high_rmse_at_least_5pct_better':boolean(z.rmse_high<=base.rmse_high*.95),
                'ordinary_rmse_no_more_than_1pct_worse':boolean(z.rmse_clean<=base.rmse_clean*1.01),
                'missed_events_no_worse':boolean(z.n_missed_events<=base.n_missed_events),
                'false_events_no_worse':boolean(z.n_false_predicted_events<=base.n_false_predicted_events),
                'matched_timing_no_worse':boolean(z.matched_peak_time_mae<=base.matched_peak_time_mae),
                'no_fold_high_rmse_more_than_5pct_worse':boolean((foldhigh.loc[arm]<=foldhigh.loc['OLD_H_full']*1.05).all())}
    hierarchy=['M_native','M_compact','M_process'];decisions={arm:gates(arm) for arm in hierarchy}
    chosen=next((a for a in hierarchy if all(decisions[a].values())),None)
    cc=pooled[pooled.scope=='common'].set_index(['arm','seed'])
    seed_controls={}
    for seed in protocol['seeds']:
        zz=cc.loc[('G_phys',seed)]
        seed_controls[str(seed)]={a:{k:boolean(zz[k]<cc.loc[(a,seed),k]) for k in ['rmse_all','rmse_high']}
                                   for a in ['D_phys','G_no_cov']}
    all_qualified=all(qualifications['phys'])
    seed_pass=all(all(v.values()) for comparisons in seed_controls.values() for v in comparisons.values())
    audit_path=OUT/'independent_verification.json'
    audit=js(audit_path) if audit_path.exists() else {'status':'pending'}
    adoption={'protocol_file':str(OUT/'protocol_before_training.json'),
              'comparison_scope':'same 834 reference-valid dates; no same-day estimation comparison',
              'hierarchy':hierarchy,'candidate_gates':decisions,'predictive_replacement_adopted':chosen is not None,
              'chosen_replacement':chosen,'physical_gan_gates':gates('G_phys'),
              'physical_gan_each_seed_vs_controls':seed_controls,
              'physical_gan_qualified_banks':int(sum(qualifications['phys'])),
              'physical_gan_all9banks_qualified':all_qualified,
              'physical_gan_adopted':all(gates('G_phys').values()) and all_qualified and seed_pass,
              'coverage_implementation_repaired':True,'peak_problem_solved':False,
              'qualification_counts':{k:int(sum(v)) for k,v in qualifications.items()},
              'independent_audit_file':str(audit_path),'independent_audit_state':audit,
              'note':'M_compact is a diagnostic candidate with lower error, not a protocol-qualified replacement. No favorable seed selection.'}
    write_json(OUT/'adoption_decision.json',adoption)
    # Every seed/arm and the unchanged real reference are retained in export.
    ref=p[(p.arm=='M_native')&(p.seed==42)].copy();ref['date']=pd.to_datetime(ref.date)
    focus=[]
    for ds in FOCUS:
        day=pd.Timestamp(ds)
        for (arm,seed),g in combined.groupby(['arm','seed']):
            win=g[g.date.between(day-pd.Timedelta(days=5),day+pd.Timedelta(days=5))]
            at=g[g.date==day]
            if at.empty:continue
            vals=win[win.predicted_pm25.notna()]
            best=vals.loc[vals.predicted_pm25.idxmax()] if len(vals) else None
            focus.append({'anchor_date':ds,'arm':arm,'seed':int(seed),
                          'reference_at_anchor':at.reference_pm25.iloc[0],
                          'prediction_at_anchor':at.predicted_pm25.iloc[0],
                          'error_at_anchor':at.predicted_pm25.iloc[0]-at.reference_pm25.iloc[0],
                          'window_max_prediction_date':str(best.date.date()) if best is not None else None,
                          'window_max_prediction':best.predicted_pm25 if best is not None else np.nan,
                          'window_max_offset_from_anchor_days':int((best.date-day).days) if best is not None and pd.notna(at.reference_pm25.iloc[0]) else None,
                          'window_definition':'anchor +/-5 calendar days; no claimed true peak if anchor reference absent'})
    focus=pd.DataFrame(focus);csv(focus,'固定五个日期_所有方案所有seed.csv')
    highest_cols=['arm','seed','scope','peak_date','peak_observed','peak_prediction','maximum_prediction','maximum_prediction_date','global_peak_date_offset_days','highest_event_matched','highest_event_offset_days']
    csv(pooled[highest_cols],'最高峰与全局最大预测_所有seed.csv')
    coverage=pd.read_csv(OUT/'availability.csv');csv(coverage,'日期覆盖.csv')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.titlesize':11,
                         'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    with PdfPages(DEST/'预测实验修复_本轮图册.pdf') as pdf:
        order=['OLD_P_last','OLD_H_full']+ARMS
        fig,axs=plt.subplots(1,3,figsize=(12.6,6.8),sharey=True,gridspec_kw={'wspace':.14})
        for ax,key,title in zip(axs,['rmse_all','rmse_high','rmse_clean'],['(a) 全部日期（834 天）','(b) 高值日（100 天）','(c) 普通日（734 天）']):
            for i,arm in enumerate(order):
                vals=cc.loc[arm,key].to_numpy(float);mid=float(vals.mean())
                color=COL.get(arm,'#4B6475' if arm.startswith('M_') else '#9B835B')
                ax.plot(vals,np.full(len(vals),i),'o',color=color,markersize=3.2,alpha=.6)
                ax.plot([vals.min(),vals.max()],[i,i],color=color,lw=1.7)
                ax.plot(mid,i,'D',color=color,markersize=4.6)
                ax.annotate(f'{mid:.2f}',(vals.max(),i),xytext=(6,0),textcoords='offset points',va='center',fontsize=8.8)
            ax.set_title(title,pad=12);ax.set_xlabel('RMSE / (μg·m⁻³)');ax.grid(axis='x',color='#e8e8e8',lw=.6)
            mn=common.loc[order,key].min();mx=common.loc[order,key].max();ax.set_xlim(mn-1.5,mx+4)
        axs[0].set_yticks(range(len(order)));axs[0].set_yticklabels([LABELS[a] for a in order]);axs[0].invert_yaxis()
        fig.subplots_adjust(left=.26,right=.98,top=.87,bottom=.16)
        fig.suptitle('提前预测：相同 834 个日期上的误差对照',y=.96,fontsize=14)
        fig.text(.5,.07,'菱形为三个 seed 的均值；线段为最小—最大值。真实数据基线每折只拟合一次，三个标记重合。',ha='center',fontsize=9)
        fig.text(.5,.035,'OLD 为 10 月 22 日预测基线；高值定义为参考 PM₂.₅ > 75 μg·m⁻³。所有方案固定同一日期集合。',ha='center',fontsize=9)
        save(fig,'01_共同834日_全部方案误差',pdf)
        legend=[Line2D([0],[0],color=COL['reference'],lw=1.25,label='日参考值'),Line2D([0],[0],color=COL['OLD_H_full'],lw=1,label='旧 H_full'),
                Line2D([0],[0],color=COL['M_compact'],lw=1.2,label='M_compact'),Line2D([0],[0],color=COL['G_phys'],lw=1.2,label='G_phys 三 seed 均值'),
                Patch(facecolor=COL['G_phys'],alpha=.16,label='G_phys 三 seed 范围')]
        def draw(ax,g):
            dates=g.date;ax.plot(dates,g.reference_pm25,color=COL['reference'],lw=1.15,zorder=5)
            for arm in ['OLD_H_full','M_compact']:
                a=combined[(combined.arm==arm)&(combined.seed==42)&combined.date.isin(dates)].sort_values('date')
                ax.plot(a.date,a.predicted_pm25,color=COL[arm],lw=1,alpha=.9,zorder=3 if arm=='M_compact' else 1)
            q=combined[(combined.arm=='G_phys')&combined.date.isin(dates)].groupby('date').predicted_pm25.agg(['min','max','mean'])
            ax.fill_between(q.index,q['min'],q['max'],color=COL['G_phys'],alpha=.16,lw=0)
            ax.plot(q.index,q['mean'],color=COL['G_phys'],lw=1,zorder=4)
            ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');ax.tick_params(direction='in');ax.set_ylim(bottom=0)
        fig,axs=plt.subplots(3,1,figsize=(12.4,8.4))
        for ax,(fold,cut,start,stop),panel in zip(axs,protocol['folds'],'abc'):
            g=ref[ref.fold.astype(str)==str(fold)].sort_values('date');draw(ax,g)
            ax.set_title(f'({panel}) {start} — {stop}',loc='left',pad=6)
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            ax.set_xlim(pd.Timestamp(start),pd.Timestamp(stop));ax.grid(axis='y',color='#ededed',lw=.6)
        fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.52,.96),ncol=5,frameon=False,fontsize=9)
        fig.suptitle('历史回测完整时间序列：按日历绘制，缺失参考不补值',y=.985,fontsize=14)
        fig.subplots_adjust(left=.075,right=.985,top=.89,bottom=.095,hspace=.42)
        fig.text(.5,.025,'本轮可对 1080/1089 个日历日输出预测；1033 日有参考值可评分。曲线未平移，参考缺失时预测仍保留。',ha='center',fontsize=9)
        save(fig,'02_预测回测_完整时间序列',pdf)
        fig,axs=plt.subplots(3,2,figsize=(11.8,9.4),gridspec_kw={'hspace':.5,'wspace':.22})
        for ax,ds,panel in zip(axs.flat,FOCUS,'abcde'):
            day=pd.Timestamp(ds);g=ref[ref.date.between(day-pd.Timedelta(days=5),day+pd.Timedelta(days=5))].sort_values('date');draw(ax,g)
            ax.set_title(f'({panel}) {ds}',loc='left',pad=7)
            ax.axvline(day,color='#999999',lw=.7,ls=':');ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
            ax.set_xlim(day-pd.Timedelta(days=5),day+pd.Timedelta(days=5));ax.set_ylim(0,310 if ds=='2018-12-01' else 220)
            actual=g.loc[g.date.eq(day),'reference_pm25'].iloc[0]
            text=f'当日参考值 {actual:.1f}' if pd.notna(actual) else '当日参考值缺失，无法评价该点'
            ax.text(.025,.93,text,transform=ax.transAxes,va='top',fontsize=9)
            if ds=='2021-01-05':ax.text(.025,.83,'本轮恢复输出；峰值仍明显低估',transform=ax.transAxes,va='top',fontsize=9,color='#8c4b24')
        ax=axs.flat[-1];ax.axis('off');ax.legend(handles=legend,loc='upper left',frameon=False,fontsize=10)
        ax.text(.03,.35,'固定展示全部五个日期。\nGAN 阴影包含 42、2026、3407 三个 seed。\n缺失参考保留空白；不移动预测日期。\n窗口最高点与事件匹配指标分别输出。',transform=ax.transAxes,fontsize=10,linespacing=1.6,va='top')
        fig.suptitle('固定五个关注日期：覆盖修复不等于峰值预测修复',y=.99,fontsize=14)
        fig.subplots_adjust(left=.08,right=.98,top=.93,bottom=.075)
        fig.text(.5,.02,'预测时刻为目标日 00:00，输入限 D−8 至 D−2 历史；含 24 小时发布缓冲假设。无未来实测气象输入。',ha='center',fontsize=9)
        save(fig,'03_固定五个日期_参考与预测',pdf)
    c=common.loc['M_compact'];pp=common.loc['M_process'];gg=common.loc['G_phys']
    improvements={k:100*(1-c[k]/base[k]) for k in ['rmse_all','rmse_high','rmse_clean']}
    showcols=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
    renamed={'rmse_all':'整体RMSE','rmse_high':'高值RMSE','rmse_clean':'普通RMSE','n_missed_events':'漏报过程','n_false_predicted_events':'误报过程','matched_peak_time_mae':'匹配峰时MAE/天'}
    t1=common.loc[['OLD_P_last','OLD_H_full']+ARMS,showcols].reset_index().rename(columns=renamed)
    t2=full.loc[ARMS,showcols].reset_index().rename(columns=renamed)
    focusbrief=focus[(focus.arm.isin(['OLD_H_full','M_compact']))&(focus.seed==42)][['anchor_date','arm','reference_at_anchor','prediction_at_anchor','window_max_prediction_date','window_max_offset_from_anchor_days']]
    text=f'''# 预测实验修复：2026-10-24

本轮已完成。修复了“历史窗口某个字段缺失就丢弃整天”的覆盖问题，尚未解决高峰幅度和时间误差。全部模型都按提前预测定义运行，未使用目标日湘潭、株洲浓度或实测气象。

## 结果与判断

- 相同 834 日上，精简过程特征 M_compact 整体 RMSE 从 {base.rmse_all:.3f} 降至 {c.rmse_all:.3f}（下降 {improvements['rmse_all']:.2f}%），高值从 {base.rmse_high:.3f} 降至 {c.rmse_high:.3f}（下降 {improvements['rmse_high']:.2f}%），普通日从 {base.rmse_clean:.3f} 降至 {c.rmse_clean:.3f}。
- M_compact 漏报过程由 {base.n_missed_events:.0f} 降至 {c.n_missed_events:.0f}，但误报由 {base.n_false_predicted_events:.0f} 增至 {c.n_false_predicted_events:.0f}，匹配峰时 MAE 由 {base.matched_peak_time_mae:.3f} 增至 {c.matched_peak_time_mae:.3f} 天。高值改善未达到预先规定 5%，故**不通过替换判据**。
- 全量过程特征 M_process 整体 RMSE 为 {pp.rmse_all:.3f}、高值为 {pp.rmse_high:.3f}；漏报 {pp.n_missed_events:.0f}、误报 {pp.n_false_predicted_events:.0f}、匹配峰时 MAE {pp.matched_peak_time_mae:.3f} 天。过程检测改善伴随高值幅度误差增加。
- 物化 GAN 为 {gg.rmse_all:.3f}/{gg.rmse_high:.3f}（整体/高值 RMSE），未优于对应真实重复与标签均值对照，且仅 {sum(qualifications['phys'])}/9 个库合格。**本轮不采用 GAN 作为已证实提升方法**；保留其软约束与生成审计，用于后续检验。
- 原 834 个有参考值的可评日期增加到 1033 个，新增 199 日；1089 个日历日中 1080 日可输出预测，其中 47 日参考值缺失，不评分。仍有 9 日缺乏可用历史 PM 信息。2021-01-05 恢复输出，但幅度仍明显低估。
- 当前所有候选均未满足完整预注册替换条件。M_compact 可保留为误差较低的诊断候选，不能宣称峰值问题已经解决。

## 同一 834 日上的完整结果

高值阈值为参考 PM₂.₅ > 75 μg·m⁻³。所有误差单位为 μg·m⁻³。GAN、真实重复和标签均值方案汇总全部三个 seed；M 系列与旧 H_full 每折仅拟合一次，重复标签不构成三个独立训练。

{markdown(t1)}

事件指标仅覆盖可观测连续片段，含边界截断事件；匹配峰时误差必须同时结合漏报、误报解读。旧 H_full、旧持久性预测来自 2026-10-22 的预测回测，与此前当天估计 RMSE≈5 的实验不是同一任务。

## 扩展至 1033 日的完整结果

下面各方案使用相同 1033 日。不能拿这些误差与上表旧基线的 834 日误差直接作提升百分比。新增 199 日的全部结果另见 CSV。

{markdown(t2)}

## 本轮方法流程

1. 将任务固定为目标日 D 的 00:00 发布预测，目标是随后 24 小时的长沙日均 PM₂.₅。保守加入 24 小时发布缓冲，仅使用 D−8 至 D−2 的长沙、湘潭、株洲历史数据。当前没有接入带发布时间记录的未来气象预报。
2. 训练/回测沿用三段历史折：2018、2019、2020，对应训练截断和 7 天空档见 protocol_before_training.json。最大允许数值日期 2021-02-21；没有触碰更晚数据或外层测试。
3. 不再要求七日全部变量完整。保留 NaN，利用 HGB 的原生缺失处理；要求至少一个城市在窗口内有 PM 观测。加入观测年龄、有效数量、最近值、短长窗差、极值、斜率与曲率。所有位移按日历完成，未压缩缺失日期，未插补目标。
4. M_native 检验覆盖规则改变；M_process 加全部过程特征；M_compact 减少冗余原始环境滞后；M_poll 检验仅污染物历史。HGB 参数固定，没有本轮搜索参数。
5. 复用前轮已冻结的 18 个预测 GAN 库，没有重新训练 GAN。合格库以真实父样本的历史特征配合生成的未来 PM 标签；物理化学约束仍在原库生成阶段保留。无协方差约束合格 {sum(qualifications['no_cov'])}/9，物化约束合格 {sum(qualifications['phys'])}/9，不合格整库回退 M_process。
6. 每个父样本与子样本总权重为 1。D 是相同父样本的真实标签重复对照；S 是父样本真实与生成标签的均值对照。对于固定历史特征和平方损失，G 与 S 的目标函数只相差不依赖预测值的常数；树的分箱、行数和叶节点实现仍可能造成结果差别。因此当前扩充没有增加新的历史输入信息，不能把波动当作 GAN 独有收益。
7. 同时在共同 834 日、全部 1033 日、新恢复 199 日评分；保存三个 seed、所有失败方案、峰值幅度、事件偏移、漏报和误报。主判断严格使用共同日期，并按预先规定的候选层次判定。

## 固定关注日期

{markdown(focusbrief)}

“窗口最高点日期”取固定 ±5 天窗口，并非完整事件匹配结果；完整事件请查 events.csv。2019-09-21 的参考值缺失，无法判断该点真实误差，图中不补造峰值。2021-01-05 此前因完整窗口筛选没有输出，本轮恢复输出不等于成功复现峰值。

## 仍存在的问题

- 最大误差仍来自极端高值；现有模型尚未利用这些历史输入准确重现突发过程，仍需区分信息时效与模型表达的限制。幅度和时序没有同时改善。
- 原始预处理脚本缺失，天气 CTGAN 插补的拟合范围与日聚合来源尚未充分确认；滞后输入只能约束模型时序，不能替上游处理证明无泄漏。
- RI=日 NO₂+MDA8 混用了平均算子，只能称反应潜势代理，不是化学守恒关系；DI=日 BLH×日风速也不等于小时乘积的日均。
- AP 的 B 值未触发原专利的强制扩充分支；当前 GAN 为机制对照，不能描述为全流程严格触发成功。
- 同一批历史年份已多次用于诊断和选择，属于开发验证，不能作为独立泛化成绩。发布缓冲是保守假设，尚无发布延迟日志支撑业务可用性。
- 没有选择最有利 seed、日期或轮次，没有事后平移曲线。复用已有思想和模型，不宣称本轮获得新的算法创新。

## 审计与文件

- 全部结果：全部方案_三seed均值.csv、全部方案_逐seed指标.csv、逐折逐seed指标.csv。
- 峰值与缺口：固定五个日期_所有方案所有seed.csv、最高峰与全局最大预测_所有seed.csv、日期覆盖.csv；完整事件在上级 events.csv。
- 决策：上级 adoption_decision.json。独立核验：上级 independent_verification.json；当前通过状态为 {audit.get('passed',False)}，重放 {audit.get('unique_HGB_models','待核验')} 个独立模型、{audit.get('replayed_fold_seed_arm_groups','待核验')} 组折/seed/方案，重算 {audit.get('recomputed_metric_groups','待核验')} 组指标；预测最大差值 {audit.get('prediction_max_abs_difference','待核验')}、指标最大差值 {audit.get('metric_max_abs_difference','待核验')}。
- 图 01 在共同日期对比全部方案；图 02 展示所有日期的真实参考与预测；图 03 固定展示五个关注日期。
- 原生缺失值处理依据：[scikit-learn HistGradientBoosting 文档](https://scikit-learn.org/stable/modules/ensemble.html#histogram-based-gradient-boosting)。
'''
    (DEST/'本轮结论.md').write_text(text,encoding='utf-8')
    print(json.dumps({'report':str(DEST),'replacement':chosen,'physical_gan_adopted':adoption['physical_gan_adopted'],'improvements_M_compact_pct':improvements},ensure_ascii=False))

if __name__=='__main__':main()
