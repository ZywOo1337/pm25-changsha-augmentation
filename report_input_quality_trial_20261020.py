from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/input_quality_trial_20261020';REPORT=OUT/'report'
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    audit=js(OUT/'audit_receipt.json');assert audit['verified'];REPORT.mkdir(exist_ok=False)
    f=pd.read_csv(OUT/'all_daily_predictions.csv',float_precision='round_trip');f['date']=pd.to_datetime(f.date)
    means=pd.read_csv(OUT/'three_seed_means.csv',float_precision='round_trip').set_index('arm')
    peaks=pd.read_csv(OUT/'highest_peaks_all_seeds.csv',float_precision='round_trip')
    gate=js(OUT/'screening_decision.json');fit=js(OUT/'training_complete.json')
    labels={'old_C':'原模型','B_C':'输入修正','Q_C':'输入修正＋覆盖降权','Q_P':'覆盖降权＋物化软约束'}
    result=means.loc[list(labels)].copy();result.insert(0,'方法',[labels[x] for x in result.index]);result.to_csv(REPORT/'主要指标.csv',encoding='utf-8-sig')
    stats=f.groupby(['arm','date']).agg(reference=('observed_pm25','first'),prediction=('predicted_pm25','mean'),minimum=('predicted_pm25','min'),maximum=('predicted_pm25','max')).reset_index()
    stats.to_csv(REPORT/'逐日三种子均值与范围.csv',index=False)
    peakmean=peaks.groupby(['arm','date'],as_index=False)[['reference','prediction']].mean();peakmean.to_csv(REPORT/'全部年度最高峰均值.csv',index=False)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'axes.unicode_minus':False,'font.size':10,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(2,2,figsize=(7.3,7.0));colors={'old_C':'#8c8c8c','B_C':'#2166ac','Q_P':'#b35806'}
    truth=stats[stats.arm.eq('old_C')].sort_values('date')
    ax=axes[0,0]
    for arm in ['old_C','Q_P']:
        g=stats[stats.arm.eq(arm)];ax.scatter(g.reference,g.prediction,s=9,c=colors[arm],alpha=.45,edgecolors='none')
    ax.plot([0,300],[0,300],'k--',lw=.9);ax.set(xlim=(0,300),ylim=(0,300),xlabel='参考浓度 / (μg·m⁻³)',ylabel='估计浓度 / (μg·m⁻³)');ax.set_aspect('equal',adjustable='box')
    ax.text(.04,.95,'(a) 全部历史评价日',transform=ax.transAxes,va='top')
    dates=sorted(peaks[peaks.arm.eq('old_C')].date.unique());handles=None
    for ax,date,letter in zip([axes[0,1],axes[1,0],axes[1,1]],dates,['b','c','d']):
        date=pd.Timestamp(date);lo=date-pd.Timedelta(days=4);hi=date+pd.Timedelta(days=4)
        t=truth[truth.date.between(lo,hi)];lines=[]
        lines.extend(ax.plot(t.date,t.reference,'ko-',lw=1.1,ms=3,label='最终表参考值'))
        for arm in ['old_C','B_C','Q_P']:
            g=stats[stats.arm.eq(arm)&stats.date.between(lo,hi)]
            lines.extend(ax.plot(g.date,g.prediction,color=colors[arm],lw=1.1,ls='--' if arm=='old_C' else '-',label=labels[arm]))
            ax.fill_between(g.date,g.minimum,g.maximum,color=colors[arm],alpha=.12,linewidth=0)
        ax.axvline(date,color='.7',lw=.6,ls=':');ax.set_ylim(0,300);ax.set_xlim(lo,hi)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.set(xlabel='日期（月–日）',ylabel='PM₂.₅ / (μg·m⁻³)');ax.text(.04,.95,f'({letter}) {date:%Y-%m-%d}',transform=ax.transAxes,va='top');handles=lines
    for ax in axes.flat:
        ax.spines[['top','right']].set_visible(False)
        ax.set_box_aspect(1)
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(.5,.005))
    fig.subplots_adjust(left=.095,right=.985,top=.98,bottom=.14,hspace=.38,wspace=.33)
    for ext in ['png','pdf','svg']:fig.savefig(REPORT/f'输入修正与覆盖降权对比.{ext}',dpi=300)
    plt.close(fig)
    # Do not select only favorable events: all 54 processes and all seeds.
    events=pd.read_csv(OUT/'event_metrics.csv',float_precision='round_trip')
    compare=events[events.arm.eq('old_C')].merge(events[events.arm.eq('Q_P')],on=['seed','fold','event_id','observed_peak_date'],suffixes=('_old','_new'),validate='one_to_one')
    assert len(compare)==162;compare.to_csv(REPORT/'主方法全部过程逐种子对照.csv',index=False)
    rows='\n'.join(f"| {labels[arm]} | {means.loc[arm,'rmse_all']:.3f} | {means.loc[arm,'rmse_high']:.3f} | {means.loc[arm,'rmse_clean']:.3f} | {means.loc[arm,'n_missed_events']:.2f} | {means.loc[arm,'n_false_predicted_events']:.2f} |" for arm in labels)
    mainpass=gate['primary_passed_all_three'];eligible=[arm for arm in ['B_C','B_A','B_P','Q_C','Q_A','Q_P'] if all(r['passed'] for r in gate['gates'] if r['arm']==arm)]
    worst=peaks[peaks.date.eq('2019-09-21')&peaks.arm.isin(['old_C','Q_P'])]
    detail='\n'.join(f"| {int(r.seed)} | {r.arm} | {r.reference:.2f} | {r.prediction:.2f} |" for r in worst.itertuples())
    verdict='预设主方法通过三个种子的联合误差与事件检查；仍只属于开发集结果。' if mainpass else '预设主方法没有通过三个种子的联合检查，不能替换当前保留模型。'
    report=f'''# 输入修正与覆盖降权实验

{verdict}

新附件 SHA256 与原长沙文件一致。沿用原始目标值、三种子、三个历史评价折，数值截止 2021-02-21。没有读取后续内部验证或外层测试；这些历史折已反复使用，结果不是盲测。

## 结果

| 方法 | 整体 RMSE | 高值 RMSE | 普通日 RMSE | 漏报过程 | 误报过程 |
|---|---:|---:|---:|---:|---:|
{rows}

RMSE 单位 μg/m³，先在每个种子的全部 1,089 天上计算，再平均三个种子。漏报/误报是每个种子按各折切分的 54 个参考高值过程对应的总数再取均值。所有原始、加性与软约束头均保留在完整结果表；表中列出预先设定的重点对照，不按结果挑选种子。

预设主方法 Q_P；通过全部三个种子联合门槛的候选：{', '.join(eligible) if eligible else '无'}。即使个别均值变好，也不等于在每个种子都通过，更不等于孤立尖峰已被解决。

2019-09-21 的完整三种子结果：

| 种子 | 方法 | 最终表参考值 | 估计值 |
|---|---|---:|---:|
{detail}

## 这轮改动及其边界

B 分支将负 PM₂.₅、负 MDA8 输入投影到零，RH 投影到 0–100，再重建历史特征与 RI 等派生项；只重训共享残差专家。局地直接专家和原邻城基线作为共同对照保持冻结，因此这不是所有历史模型输入的完整重建。提供的目标值没有被截断或改写，负的辅助城市目标仍按原有规则排除。

Q 分支在 B 基础上，对训练样本采用固定权重：该城市当日档案 PM₂.₅ 有效小时不足 20 时取 0.25，其余取 1，并归一化至均值 1。融合训练也只对自己的过去长沙折外样本使用同一规则。推理不需要小时覆盖标记；没有使用小时档案的浓度值。覆盖不足只是可信度代理，不能视为最终表的真实插补标记。

C 为凸组合；A 增加化学对比量校正；P 在 A 上保留此前同样的软方向惩罚。Q_A 与 Q_P 构成物化软约束的匹配对照。RI=NO₂+MDA8 仍是日尺度代理，不能当作化学守恒或全模型单调约束。

本轮完成 {fit['new_tree_fits']} 次新树模型训练、{24-fit['new_tree_fits']} 次精确输入匹配后的旧模型复用，以及 54 个小型融合头拟合。没有 GAN 新训练或扩充；旧 GAN 记录未改动，本轮结果不能冒充完整专利 GAN 方法的成功复现。

## 核验

独立代码重新计算了 24 个共享专家的 JSON 前向结果、54 个融合头的预测和最优性残差，检查了每个训练日期及权重来源；81 组指标、1,458 条逐方法逐种子过程记录均保留。原参考值与历史文件哈希未改动。全套最高峰结果、全部过程漏报/误报及对比图均在本目录与上级目录。

本轮检验的是输入质量和训练可靠性处理是否能改善现有模型。若联合门槛未通过，就保留原模型和本轮失败结果，不继续围绕 196.04 单点选择权重，也不替换其标签。
'''
    (REPORT/'本轮结论.md').write_text(report,encoding='utf-8')
    receipt=dict(completed=True,independent_audit_verified=True,primary_passed_all_three=mainpass,secondary_eligible=eligible,
        plot='输入修正与覆盖降权对比.png',all_three_seeds_retained=True,all_reference_days_retained=True,
        report_sources={str(p):sha(p) for p in [OUT/'all_daily_predictions.csv',OUT/'three_seed_means.csv',OUT/'audit_receipt.json',OUT/'screening_decision.json']})
    (REPORT/'交付核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
