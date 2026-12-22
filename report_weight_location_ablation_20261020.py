from pathlib import Path
import json,hashlib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/weight_location_ablation_20261020';REPORT=OUT/'report'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    REPORT.mkdir(exist_ok=True);assert js(OUT/'audit_receipt.json')['verified']
    f=pd.read_csv(OUT/'all_daily_predictions.csv',float_precision='round_trip');f.date=pd.to_datetime(f.date)
    means=pd.read_csv(OUT/'three_seed_means.csv',float_precision='round_trip').set_index('arm')
    summary=f.groupby(['arm','date'],as_index=False).agg(reference=('observed_pm25','first'),prediction=('predicted_pm25','mean'),minimum=('predicted_pm25','min'),maximum=('predicted_pm25','max'))
    labels={'old_C':'原模型','B_C':'输入修正','Q_C':'输入修正＋覆盖降权','Q_P':'双层降权＋物化软约束','U_P':'仅专家降权＋物化软约束'}
    table=means.loc[list(labels)].copy();table.insert(0,'方法',[labels[k] for k in table.index]);table.to_csv(REPORT/'本轮主要对照.csv',encoding='utf-8-sig')
    dates=['2018-12-01','2019-09-21','2021-01-05'];peaks=summary[summary.date.isin(pd.to_datetime(dates))].copy();peaks.to_csv(REPORT/'三年度最高峰全部方法.csv',index=False)
    summary.to_csv(REPORT/'逐日均值与种子范围.csv',index=False)
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'axes.unicode_minus':False,'font.size':10,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(10.2,3.5));handles=[]
    for i,(ax,date) in enumerate(zip(axes,dates)):
        d=pd.Timestamp(date);lo=d-pd.Timedelta(days=4);hi=d+pd.Timedelta(days=4);r=summary[summary.arm.eq('old_C')&summary.date.between(lo,hi)]
        lines=ax.plot(r.date,r.reference,'ko-',lw=1.2,ms=3,label='最终表参考值')
        for arm,color,style,label in [('old_C','#888888','--','原模型'),('Q_C','#2166ac','-','输入修正＋覆盖降权'),('U_P','#b35806','-','仅专家降权＋物化软约束')]:
            g=summary[summary.arm.eq(arm)&summary.date.between(lo,hi)]
            lines+=ax.plot(g.date,g.prediction,color=color,ls=style,lw=1.2,label=label)
            ax.fill_between(g.date,g.minimum,g.maximum,color=color,alpha=.12,linewidth=0)
        ax.axvline(d,color='.7',lw=.6,ls=':');ax.set(xlim=(lo,hi),ylim=(0,300),xlabel='日期（月–日）')
        ax.set_yticks([0,60,120,180,240,300]);ax.xaxis.set_major_locator(mdates.DayLocator(interval=2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.text(.04,.96,f'({chr(97+i)}) {date}',transform=ax.transAxes,va='top');ax.spines[['top','right']].set_visible(False);handles=lines
    axes[0].set_ylabel('PM₂.₅ / (μg·m⁻³)')
    fig.legend(handles=handles,ncol=4,frameon=False,fontsize=9,loc='lower center',bbox_to_anchor=(.5,.015))
    fig.subplots_adjust(left=.065,right=.99,top=.97,bottom=.23,wspace=.22)
    for ext in ['png','pdf','svg']:fig.savefig(REPORT/f'本轮最高峰对比.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
    rows='\n'.join(f"| {labels[a]} | {means.loc[a,'rmse_all']:.3f} | {means.loc[a,'rmse_high']:.3f} | {means.loc[a,'rmse_clean']:.3f} | {means.loc[a,'n_missed_events']:.2f} | {means.loc[a,'n_false_predicted_events']:.2f} |" for a in labels)
    peakrows='\n'.join(f"| {labels[a]} | {peaks[peaks.arm.eq(a)&peaks.date.eq(pd.Timestamp('2019-09-21'))].prediction.iloc[0]:.2f} |" for a in labels)
    gate=js(OUT/'screening_decision.json');assert not gate['eligible']
    report=f'''# 本轮完整结论

本轮跑完。输入修正与覆盖降权带来很小的整体/高值均值改善，但没有一个候选同时通过三个种子的全部检查。保留原模型，不把这轮结果宣称为修复成功。

| 方法 | 整体 RMSE | 高值 RMSE | 普通日 RMSE | 漏报过程 | 误报过程 |
|---|---:|---:|---:|---:|---:|
{rows}

单位 μg/m³；三个种子各自汇总 1,089 天后再取均值。过程数按各折切分后汇总，每个种子共 54 个参考高值过程。各方法完整逐日预测、全部种子和失败结果都保留。

## 本轮能确定什么

1. 修正少量负污染物输入不足以改善当前高值问题。B_C 高值 RMSE 从 18.344 变为 18.403。
2. 同时在共享专家和融合层使用覆盖降权，Q_C 高值 RMSE 降到 18.245（约改善 0.54%），整体降到 8.296（约改善 0.20%）；但普通日误差和误报略增，未通过联合门槛。
3. 加性和物化校正头对融合层降权较敏感。只保留专家降权、取消融合层降权后，物化版本整体 RMSE 从 8.526 降到 8.484，普通日从 6.211 降到 6.139，但仍弱于原 C；高值从 18.522 升到 18.541。这表明这轮融合层降权在物化头上损害了普通日拟合，不能推广为所有结构都应取消降权：凸组合 Q_C 仍好于 U_C 的总体和普通日误差。
4. 这些结果不证明物理化学机制无效。当前 P 只是对一个附加线性校正头施加软方向惩罚，并非完整化学过程模型，也不约束全部树模型的响应。Q_A→Q_P 的结果已单独保留，不能把附加校正、覆盖权重和物化惩罚的作用混为一谈。

## 最难的日期没有解决

2019-09-21 最终表参考值为 196.04，三种子均值如下。

| 方法 | 估计值 |
|---|---:|
{peakrows}

没有删掉这个日期，没有修改其标签，也没有移动预测曲线。不能仅凭低估或小数精度认定参考值错误。

另外下载检查了同日公开国控站点档案。该档案的 PM₂.₅ 记录也只有 0、1、2、3、16 时，不能补齐此前城市档案的缺测，因而仍不足以核实全天峰值。数据说明见 [历史档案提供方](https://quotsoft.net/air/)，实际文件见 [2019-09-21 站点档案](https://quotsoft.net/air/data/china_sites_20190921.csv)。下载哈希和小时列表保存在上一轮目录 `station_source_check/receipt.json`；没有把这些浓度用于训练或替换目标。

## 实验范围

新附件与原长沙文件 SHA256 一致；同一原表目标值保留。数值范围仍截止 2021-02-21，当前任务为当天浓度估计，允许当日邻城数据。未读取之后的内部验证或外层测试；三个历史折已反复用于开发，不能用作盲测结论。

预设实验完成 24 个共享残差树模型和 54 个融合头。看到其结果后，另做 27 个融合头的降权位置消融；这部分明确属于事后探索，没有新增树模型。共 24 次树模型训练、81 个小型融合头拟合，无新 GAN。旧 GAN 记录和当前原模型均未覆盖。

预设实验有独立脚本完成 24 个 JSON 树模型重放和 54 个融合头 KKT/预测检查；补充消融另做独立目标函数与代数复算。最高峰对比展示三个年度全部最高参考峰，线为三种子均值、浅色带为最小至最大范围。全部 12 种保留/候选方法详见上级 `three_seed_means.csv`，图和正文不按有利种子选取结果。

当前判断：这轮质量处理还不足以修复孤立尖峰，不能继续把少量负输入当成主因。下一步若要突破，需要补充能识别局地突增的独立信息，或重建具有明确时间窗口和缺测标记的数据分支；新数据分支应单列验证，不能换了参考值后声称原任务误差下降。
'''
    (REPORT/'本轮完整结论.md').write_text(report,encoding='utf-8')
    result=dict(completed=True,prespecified_primary_passed=False,posthoc_eligible=gate['eligible'],retained_model='old_C',
        peak_20190921_solved=False,new_tree_fits=24,new_head_fits=81,new_GAN_fits=0,
        source_hashes={str(p):sha(p) for p in [OUT/'all_daily_predictions.csv',OUT/'three_seed_means.csv',OUT/'audit_receipt.json',OUT/'screening_decision.json']})
    (REPORT/'交付核验.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(table.to_string())

if __name__=='__main__':main()
