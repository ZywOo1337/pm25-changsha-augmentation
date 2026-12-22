"""Cross-source audit and additive final report; old labels/metrics are immutable."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rethink_identifiability_20261020'
EXT=OUT/'external_reference_check';WIN=EXT/'daily_window_diagnostic';PRO=EXT/'timestamp_profile'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert read(OUT/'audit_receipt.json')['verified']
    dest=OUT/'data_findings';dest.mkdir(exist_ok=False)
    plan=read(EXT/'protocol_before_download.json');profile=csv(PRO/'monthly_control_profile.csv');allw=csv(PRO/'all_offset_diagnostics_NOT_model_predictions.csv')
    # Independent point lookup replay of candidate window means, all cities/variables.
    lookups={};count=0
    for r in read(WIN/'download_receipts.json'):
        if not r.get('parsed'):continue
        p=Path(r['path']);assert sha(p)==r['sha256'];f=csv(p);assert f.date.max()<=20210221
        for _,row in f[f.type.isin(['PM2.5','NO2'])].iterrows():
            stamp=pd.Timestamp(str(int(row.date)))+pd.Timedelta(hours=int(row.hour));key=(stamp,row.type)
            assert key not in lookups;lookups[key]=row
    selection=allw[allw.offset.isin([0,6,8])]
    for _,row in selection.iterrows():
        start=pd.Timestamp(row.date)+pd.Timedelta(hours=int(row.offset));kind='PM2.5' if row.variable=='PM25' else 'NO2'
        values=[]
        for i in range(24):
            record=lookups.get((start+pd.Timedelta(hours=i),kind))
            if record is not None and pd.notna(record[row.city]):values.append(float(record[row.city]))
        assert len(values)==row.n_hours
        np.testing.assert_allclose(sum(values)/len(values) if values else np.nan,row.archive_mean,atol=1e-10,rtol=1e-12,equal_nan=True);count+=1
    models=csv(OUT/'all_daily_predictions.csv');c=models[models.arm=='C_oof_simplex'];unverified=['2018-12-26','2019-08-22','2019-09-21']
    shares=[]
    for seed,g in c.groupby('seed'):
        sq=(g.predicted_pm25-g.observed_pm25)**2;tail=g.observed_pm25-g.b0>25
        shares.append(dict(seed=seed,three_date_SSE_share_all=float(sq[g.date.isin(unverified)].sum()/sq.sum()),three_date_SSE_share_positive_tail=float(sq[g.date.isin(unverified)].sum()/sq[tail].sum())))
    pd.DataFrame(shares).to_csv(dest/'待核实三日误差占比_不删点.csv',index=False,encoding='utf-8-sig')
    # Show insufficient coverage as missing comparison, never call 1/5/6-hour mean daily truth.
    tail=[]
    for date in plan['tail_dates']:
        z=allw[(allw.city=='长沙')&(allw.variable=='PM25')&(allw.date==date)].set_index('offset')
        tail.append(dict(date=date,final_PM25=z.loc[0,'final_value'],valid_hours_window0=int(z.loc[0,'n_hours']),
            archive_window0_mean_if_covered=z.loc[0,'archive_mean'] if z.loc[0,'n_hours']>=20 else np.nan,
            valid_hours_window6=int(z.loc[6,'n_hours']),archive_window6_mean_if_covered=z.loc[6,'archive_mean'] if z.loc[6,'n_hours']>=20 else np.nan,
            note='coverage insufficient; label provenance unresolved' if z.loc[6,'n_hours']<20 else 'aggregation-window comparison, not certified replacement'))
    tails=pd.DataFrame(tail);tails.to_csv(dest/'全部8日来源核查.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.unicode_minus':False,'axes.linewidth':.8,
        'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'svg.fonttype':'path'})
    fig,axes=plt.subplots(1,2,figsize=(8.8,3.7));fig.subplots_adjust(left=.09,right=.98,bottom=.28,top=.87,wspace=.30)
    ax=axes[0]
    for city,color in [('长沙','#2473a6'),('湘潭','#dc9c3a'),('株洲','#c65443')]:
        z=profile[(profile.city==city)&(profile.variable=='PM25')].sort_values('offset');ax.plot(z.offset,z.MAE,label=city,color=color,lw=1.5)
    ax.axvline(0,color='#888888',ls=':',lw=.8);ax.axvline(6,color='#888888',ls=':',lw=.8)
    ax.set_xticks([-12,-6,0,6,12]);ax.set_xlabel('24 小时汇总窗口起点 / h');ax.set_ylabel('与最终表的 MAE / (μg·m⁻³)');ax.set_title('(a) 36 个固定普通对照日',loc='left');ax.legend(frameon=False)
    ax=axes[1];g=tails[tails.date.isin(unverified)]
    bars=ax.bar(range(3),g.valid_hours_window0,width=.58,color='#78929d');ax.axhline(20,color='#999999',ls=':',lw=1)
    for i,(_,r) in enumerate(g.iterrows()):ax.text(i,r.valid_hours_window0+.7,str(r.valid_hours_window0),ha='center')
    ax.set_ylim(0,25);ax.set_yticks([0,6,12,18,24]);ax.set_xticks(range(3),g.date,rotation=20,ha='right');ax.set_ylabel('公开档案当天有效小时数');ax.set_title('(b) 三个待核实目标标签',loc='left')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.text(.09,.10,'窗口分析用于核查日统计口径；没有平移预测、修改标签或重算模型成绩。',fontsize=8)
    fig.text(.09,.04,'公开档案为 CNEMC 实时数据的第三方存档；缺测不能证明最终表标签错误。',fontsize=8)
    for ext in ['png','pdf','svg']:fig.savefig(dest/f'数据口径与覆盖核查.{ext}',dpi=400)
    plt.close(fig)
    p=profile[(profile.city=='长沙')&(profile.variable=='PM25')].set_index('offset')
    mean_share=pd.DataFrame(shares).mean(numeric_only=True)
    table='| 日期 | 最终表 PM₂.₅ | 00 时起窗口有效小时 | 00 时起均值* | 06 时起均值* |\n|---|---:|---:|---:|---:|\n'
    for r in tails.itertuples():
        value=lambda x:'—' if pd.isna(x) else f'{x:.2f}'
        table+=f'| {r.date} | {r.final_PM25:.2f} | {r.valid_hours_window0} | {value(r.archive_window0_mean_if_covered)} | {value(r.archive_window6_mean_if_covered)} |\n'
    report=f'''# 重新梳理后的优先结论

这次不只做参数修改。已完成 24 个分类诊断、18 个校正模型、全部前向与事件核验，又补查了公开小时档案。**新模型仍未解决局地峰；更优先的问题是最终表的日统计口径和极端目标来源。**

## 1. 新发现：日统计边界存在明显线索

先固定全部 8 个局地正偏离日、两个区域峰及各月 15 日的 36 个普通对照日，再下载历史小时记录。之后对 -8/0/+8 小时窗口核查，发现后移窗口更接近最终表；进一步进行 -12～+12 小时的事后窗口诊断。全部候选和结果均保留，未按这一结果修正模型或标签。

在相同 36 个长沙普通对照日上，最终表 PM₂.₅ 与档案小时均值的 MAE：

| 汇总起点（按档案小时标签） | MAE / μg·m⁻³ |
|---|---:|
| 当天 00 时 | {p.loc[0,'MAE']:.3f} |
| 当天 06 时，延续至次日 05 时 | {p.loc[6,'MAE']:.3f} |
| 当天 08 时，延续至次日 07 时 | {p.loc[8,'MAE']:.3f} |

三城市 PM₂.₅ 的这一探索性最小点均在 +6 小时，但 NO₂ 各城最小点并不完全相同。这是**必须追查上游日均聚合的证据**，不是已证明的时区定义，也不等于已证明气象和污染物错配；站点集合、缺测、整点代表区间、聚合顺序均可能影响差异。不能根据误差最小就将预测事后平移 6 小时，更不能据此宣称原来的一天滞后已解决。

例：2018-11-30 最终表 208.00，00 时起小时均值 151.92，06 时起为 206.50；2021-02-11 最终表 165.22，00 时起 85.75，06 时起 167.58。统计边界可以解释这类“与外部日均不一致”的大部分差异，因此不能贸然删为异常点。

## 2. 最难的目标值尚无充分观测支撑

{table}
*只有至少 20 个有效小时才展示为本次可比较均值；这是核查覆盖规则，不代表官方审核日均。档案缺失 2018-12-26 文件；2019-08-22、2019-09-21 的当天 00 时窗口分别仅有 6、5 个小时，06 时窗口更少。**不能将这些少量小时的均值当真实日均去替换 101.23 或 196.04。**

这些日期在本地最终表是否经过目标 PM₂.₅ 插补、人工异常注入或其他处理，现有工作目录没有可追溯的上游脚本/逐格掩码证明。缺测相合是待核查线索，不能据文件名或小数位数认定标签伪造。公开档案是第三方保存的 CNEMC 实时记录，并非原始制表流程的官方审核证明。

上述三个待核实日合计贡献现有 C 总平方误差的 **{mean_share.three_date_SSE_share_all:.1%}**、8 个局地正偏离日平方误差的 **{mean_share.three_date_SSE_share_positive_tail:.1%}**（每 seed 算比例再平均）。目前保留所有点和成绩。继续把这些值当确定观测峰强行拟合，可能把优化目标设错；也可能确有档案缺失的真实事件，必须核查后再判。

## 3. 本轮模型修复解决了什么

上一轮无界配对校正的额外损害部分消除：整体/高值 RMSE 从 9.714/22.043 降至 8.778/19.005。但现有 C 仍更好，为 8.313/18.344，新增模型不采用。全部三个 seed 和不合格结果均保留。

C 是凸组合，2019-09-21 三个 seed 的可达上限均仅 70.82，低于参考标签 196.04；全部 8 个局地正偏离日都超出 C 输入预测的上界。因此仅调整融合权重不可能修复这些点。

补充两邻城各自环境后，正偏离概率 AP 从平均 0.0744 至 0.0826，说明有少量排序信号；预设 0.10 阈值下三 seed 对 8 日只识别 0/1/0 日，不能据此训练一个被宣称可靠的局地峰专家，也不能断言输入绝对没有信息。

## 4. 接下来应按这个顺序重建实验

**日统计口径与标签来源核验 → 统一小时到日的聚合 → 区域基准＋局地增量 → 分层物化 GAN 消融 → 冻结后的独立评价。**

首先确认 PM₂.₅、NO₂、MDA8 和 ERA5 气象各自的时区、小时区间、日界及聚合方法。06 时最小差异仅作排查提示，不自动作为正确口径。所有城市、训练年份和评价年份按同一预先确认规则处理。

随后保留逐格来源：原观测、插补、生成及未知。需要核实原始小时/站点记录及现有 CTGAN/异常处理脚本；当前这些资料缺失，不能替它们作推断。未来主要准确率在具备可追溯目标观测且满足固定覆盖规则的日期报告，同时保留全表回顾结果；不能只删除模型失败的三天或替换其中一个峰。此次所有指标仍使用完整原表，未进行这种重评。

再训练区域共同变化与局地增量。局地分支必须可由推理时已有信息识别；若输入不足，应补充可追溯的小时/站点、共排放污染物或排放活动信息，不能用生成数量代替观测信息。当前当天估计任务继续保留，不能改称提前预报。

保留 DI/RI 思路，单独比较无扩充、无物化 GAN、物化 GAN；每折在训练前缀内拟合和生成。RI=NO₂+MDA8 是代理，软协方差或条件斜率不等于守恒，也不保证某日必须出峰。现有 C 和本轮分类/校正均不包含新 GAN 训练，不能将其变化归功于 GAN。

当前历史折已反复使用，不作为新盲测。全程未读取 2021-02-21 之后的数值；未移动模型曲线、改原标签或触碰外层测试。当前最稳妥的模型仍是 C；下一次大规模训练应先有明确的数据日界与目标来源，而非再围绕 196.04 单点调参。

## 来源与可复核文件

- [公开历史档案及格式说明](https://quotsoft.net/air/)：小时 PM₂.₅ 与 PM₂.₅_24h 是不同类型。这里只下载预定历史日期，完整 URL、状态、原 CSV 和 SHA256 已保存。
- [uEMEP 原论文](https://gmd.copernicus.org/articles/13/6303/2020/)的区域/局地分解依赖排放和输送信息；我们的邻城均值只是统计基准。
- [DIR 原论文](https://proceedings.mlr.press/v139/yang21m.html)与[SER 原论文](https://proceedings.mlr.press/v318/rashiwa26a.html)提供不平衡学习与分段思路，不能替代目标数据来源核验。论文方法比较详见 ../report/实验重梳理与本轮结论.md。

模型完整报告：../report/实验重梳理与本轮结论.md；窗口逐日结果：../external_reference_check/timestamp_profile/；本核验只作数据诊断，不提供替换后的成绩。
'''
    (dest/'重新梳理_数据发现与修复顺序.md').write_text(report,encoding='utf-8')
    receipt=dict(verified=True,window_replays=count,new_fits=0,label_changes=0,prediction_shifts=0,
        model_audit_verified=True,external_source_is_mirror=True,upstream_window_not_confirmed=True,
        artifacts={p.name:sha(p) for p in dest.iterdir() if p.is_file()},script_sha256=sha(__file__))
    (dest/'核验记录.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Window replays:',count);print(pd.DataFrame(shares).to_string(index=False));print(table)
if __name__=='__main__':main()
