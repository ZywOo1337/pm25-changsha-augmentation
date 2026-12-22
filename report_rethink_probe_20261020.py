"""Scientific report of frozen diagnostics; does not fit or select models."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rethink_identifiability_20261020'
SRC=ROOT/'outputs/context_pair_correction_20261019_repaired'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert read(OUT/'audit_receipt.json')['verified']
    rep=OUT/'report';rep.mkdir(exist_ok=False)
    d=csv(OUT/'all_daily_predictions.csv');m=csv(OUT/'pooled_metrics.csv');probe=csv(OUT/'probe_all_dates.csv');pm=csv(OUT/'probe_pooled_metrics.csv')
    means=m.groupby('arm').mean(numeric_only=True)
    keep=['C_oof_simplex','I_context','KP_pair_context_soft','BK_bounded_pair','BKP_bounded_pair_soft']
    label={'C_oof_simplex':'现有组合 C','I_context':'无配对项 I','KP_pair_context_soft':'上一轮 KP','BK_bounded_pair':'有界配对 BK','BKP_bounded_pair_soft':'有界配对＋软约束'}
    colors=['#2473a6','#789279','#c65443','#8e79a7','#dc9c3a']
    cols=['rmse_all','rmse_high','rmse_clean','n_missed_events','n_false_predicted_events','weighted_timing_cost']
    means.loc[keep,cols].to_csv(rep/'主要结果.csv',encoding='utf-8-sig')
    full=d[d.arm.isin(keep)].copy();full['local_residual']=full.observed_pm25-full.b0
    tails=full[full.local_residual>25].copy();assert tails.date.nunique()==8 and len(tails)==8*5*3
    tails.to_csv(rep/'全部局地突增日_三种子.csv',index=False,encoding='utf-8-sig')
    peaks=csv(OUT/'fold_metrics.csv');peaks[peaks.arm.isin(keep)][['seed','fold','arm','peak_date','peak_observed','peak_prediction','maximum_prediction_date','highest_event_matched','highest_event_offset_days']].to_csv(rep/'全部最高峰_三种子.csv',index=False,encoding='utf-8-sig')
    positive=probe[probe.target==2];positive.to_csv(rep/'全部局地突增日_识别概率.csv',index=False,encoding='utf-8-sig')
    # All positive-tail days, not just the most visually favorable case.
    plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':9,'axes.linewidth':.8,
        'axes.unicode_minus':False,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'svg.fonttype':'path'})
    dates=sorted(tails.date.unique());fig,axes=plt.subplots(2,1,figsize=(8.2,6.4));fig.subplots_adjust(left=.10,right=.98,top=.88,bottom=.13,hspace=.62)
    ax=axes[0];obs=tails.groupby('date').observed_pm25.first().reindex(dates)
    ax.plot(range(8),obs,'ko-',label='参考值',lw=1.4,ms=4)
    for arm,color in zip(['C_oof_simplex','KP_pair_context_soft','BKP_bounded_pair_soft'],[colors[0],colors[2],colors[4]]):
        g=tails[tails.arm==arm].groupby('date').predicted_pm25.agg(['mean','min','max']).reindex(dates)
        ax.errorbar(range(8),g['mean'],yerr=np.vstack([g['mean']-g['min'],g['max']-g['mean']]),fmt='o--',ms=3,lw=1,capsize=2,label=label[arm],color=color)
    ax.set_ylabel('PM₂.₅ / (μg·m⁻³)');ax.set_ylim(bottom=0);ax.set_xticks(range(8),dates,rotation=25,ha='right');ax.set_title('(a) 全部 8 个局地正偏离日：浓度估计',loc='left')
    ax.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.43),fontsize=9)
    ax=axes[1]
    for view,color,title in [('current59','#2473a6','现有输入'),('peer_environment139','#bc7541','补充邻城环境')]:
        q=positive[(positive.view==view)&(positive.learner=='catboost')].groupby('date').p_positive.agg(['mean','min','max']).reindex(dates)
        ax.errorbar(range(8),q['mean'],yerr=np.vstack([q['mean']-q['min'],q['max']-q['mean']]),fmt='o-',color=color,lw=1.1,capsize=3,label=title)
    ax.axhline(.1,color='#777777',ls=':',lw=1,label='预设识别阈值 0.10');ax.set_ylim(0,1);ax.set_ylabel('局地正偏离概率');ax.set_xticks(range(8),dates,rotation=25,ha='right')
    ax.set_title('(b) 分类诊断：是否识别出局地正偏离',loc='left');ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper right')
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.text(.1,.02,'局地正偏离：长沙参考值 − 两邻城当日均值 > 25 μg·m⁻³；点为三种子均值，误差棒为范围。',fontsize=8)
    for ext in ['png','pdf','svg']:fig.savefig(rep/f'局地突增诊断.{ext}',dpi=400)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9.2,3.1));fig.subplots_adjust(left=.07,right=.99,bottom=.30,top=.84,wspace=.35)
    for ax,col,title in zip(axes,['rmse_all','rmse_high','rmse_clean'],['整体','高值日（>75）','普通日（≤75）']):
        v=means.loc[keep,col];ax.bar(range(5),v,color=colors,width=.62)
        for j,arm in enumerate(keep):
            values=m[m.arm==arm][col].to_numpy();ax.scatter(j+np.array([-.13,0,.13]),values,facecolors='white',edgecolors='#333333',s=14,lw=.6,zorder=3)
            ax.text(j,v[arm]+.02*v.max(),f'{v[arm]:.2f}',ha='center',fontsize=8)
        ax.set_xticks(range(5),['C','I','KP','BK','BKP']);ax.set_ylim(0,v.max()*1.2);ax.set_title(title);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('RMSE / (μg·m⁻³)')
    fig.text(.07,.12,'C：现有组合；I：无配对项；KP：上一轮；BK：有界配对；BKP：有界配对＋软约束。',fontsize=8)
    fig.text(.07,.055,'柱为三个种子各自池化 RMSE 的均值；白点为每个种子。历史评价年份已反复使用。',fontsize=8)
    for ext in ['png','pdf','svg']:fig.savefig(rep/f'修复对照.{ext}',dpi=400)
    plt.close(fig)
    tailstats=[]
    for (arm,seed),v in tails.groupby(['arm','seed']):
        err=v.predicted_pm25-v.observed_pm25;tailstats.append(dict(arm=arm,seed=seed,rmse=float(np.sqrt(np.mean(err**2))),bias=float(err.mean()),underestimated=int((err<0).sum())))
    pd.DataFrame(tailstats).to_csv(rep/'局地突增误差.csv',index=False,encoding='utf-8-sig')
    decomposition=[]
    for (arm,seed),g in full.groupby(['arm','seed']):
        err=(g.predicted_pm25-g.observed_pm25)**2;total=err.sum()
        for name,mask in [('positive_tail',g.local_residual>25),('negative_tail',g.local_residual<-25),('middle',g.local_residual.abs()<=25)]:
            decomposition.append(dict(arm=arm,seed=seed,group=name,n=int(mask.sum()),SSE=float(err[mask].sum()),SSE_share=float(err[mask].sum()/total),RMSE=float(np.sqrt(err[mask].mean()))))
    decomposition=pd.DataFrame(decomposition);decomposition.to_csv(rep/'误差来源分解.csv',index=False,encoding='utf-8-sig')
    share=decomposition[(decomposition.arm=='C_oof_simplex')&(decomposition.group=='positive_tail')].SSE_share.mean()
    cb=pm[pm.learner=='catboost'].groupby('view').mean(numeric_only=True)
    peak=d[(d.date=='2019-09-21')&d.arm.isin(keep)].groupby('arm').predicted_pm25.mean()
    table='| 方法 | 整体 RMSE | 高值 RMSE | 普通日 RMSE | 漏报过程 | 误报过程 |\n|---|---:|---:|---:|---:|---:|\n'
    for arm in keep:
        r=means.loc[arm];table+=f'| {label[arm]} | {r.rmse_all:.3f} | {r.rmse_high:.3f} | {r.rmse_clean:.3f} | {r.n_missed_events:.2f} | {r.n_false_predicted_events:.2f} |\n'
    ctable='| 分类输入 | 正偏离 AP | 正偏离 Brier | 0.10 阈值召回率 | 误报日数 |\n|---|---:|---:|---:|---:|\n'
    for view in ['current59','peer_environment139']:
        r=cb.loc[view];ctable+=f'| {view} | {r.positive_AP:.4f} | {r.positive_brier:.5f} | {r["positive_t0.1_recall"]:.1%} | {r["positive_t0.1_fp"]:.2f} |\n'
    gate=read(OUT/'screening_decision.json');pg=read(OUT/'probe_gate.json')
    bound=csv(OUT/'convex_ceiling_diagnostic/bounds_by_group.csv')
    bound_mean=bound[bound.group=='positive_tail'].optimistic_oracle_RMSE_lower_bound.mean()
    text=f'''# 实验重梳理与本轮检验

## 目前真正的问题

任务统一为**当天浓度估计**。同日邻城 PM₂.₅ 和全日气象可作输入；结果不能叫提前一天预报。三历史折共 1089 日，评价截止 2021-02-21，其中 PM₂.₅>75 为 122 日，连续高值过程 54 个。三个 seed 共用这些日期，不是三倍独立样本。

主要难点已从普遍跟随历史值，转为**局地强偏离漏估**：长沙与邻城同步的高峰能较好恢复，长沙独有的峰仍低估。r=长沙参考标签−两邻城均值>25 有 8 日，其中 r>50 仅 2 日；各折训练 r>50 仅 3、3、5 日。不能把每一次峰值失败都叫滞后一天。

这 8 日只占全部日期的 0.735%，却贡献现有 C 全部平方误差的约 **{share:.1%}**（逐 seed 比例取均值）。这是应优先攻克的误差来源，详细正尾/负尾/中间组分解全部保留。

第二个已定位问题是新增配对乘积造成的额外损害。它存在跨年尺度漂移；上一轮错误集中在少数日期。2019-09-21 的单列配对值却在训练范围内，因此缩小外推只能修一部分机制。

此外，现有最优 C 存在**可以直接证明的结构上限**：它是 B0、直接模型和残差模型的凸组合。全部 8 个局地正偏离日、全部三个 seed，参考值都高于三个输入的最大值。即使允许逐日用真实标签选最有利权重，局地正偏离 RMSE 的乐观下界仍为 {bound_mean:.2f} μg/m³（各 seed 下界的均值）；这不是可实现成绩。2019-09-21 三个 seed 的组合上限均为 70.82，参考值为 196.04。**仅优化现有组合权重不可能解决这一天。** 必须产生有新信息或新响应能力的局地增量。全部日期数学界限保存在 convex_ceiling_diagnostic，未作为推理预测。

第三个问题是评价与叙述：整体 RMSE 能掩盖局地峰失败；匹配峰时误差能因漏报增加而下降；已看过的年份不能继续当独立盲测；软符号约束有效不能等同于专利有效或化学因果被证实。

“高值点恰好均匀分布在 1∶1 线两侧”不能单独当验收标准。平方损失估计条件均值，而按事后高参考值挑出的子集也包含不可预见的正偏差；即使总体条件均值正确，这个子集仍可能低估。这里不据此为 125 μg/m³ 的漏峰辩护：应同时报告高值误差与普通日误报，检验输入是否包含可利用的局地信号，不能为图形对称而把所有浓度上移。

## 这次实际做了什么

训练前冻结协议，完成 24 个分类诊断模型（18 个 CatBoost＋6 个确定性逻辑回归）及 18 个有界配对校正模型。没有重训历史模型，没有新生成样本。原 checkpoint、结果及代码保持不变。

识别诊断使用 r<−25、−25≤r≤25、r>25 三类。用原始类别比例、固定配置、向前时间验证，比较现有信息等价的 59 列与新增两邻城各自环境及环境变化的 139 列。**只取邻城环境列**，避免整行拼接把长沙当天 PM₂.₅ 从邻城的邻居字段偷带回来。分类器只诊断，不用于按真实类别路由浓度。逻辑回归每折每视图只拟合一次，不伪装成三种子重复。

有界配对修复保留原时间 OOF 行、专家预测、尺度、损失、正则、soft physics 和门槛，仅把三项配对输入的标准化值 z 转为 z/√(1+z²)，再用该折 OOF 训练统计标准化。这限制配对项对任意极端输入的贡献，不限制整个模型的其他项，不删除任何点。BK→BKP 单独检验软先验作用；KP→BKP 检验表示修复，不能归因于增强数据。

## 本轮浓度结果

{table}
单位 μg/m³；各 seed 先池化三折日误差再开方，表中再取 seed 均值。漏报和误报为 54 个真实过程上的计数均值。

2019-09-21 参考值 196.04：C={peak['C_oof_simplex']:.2f}、上一轮 KP={peak['KP_pair_context_soft']:.2f}、本轮 BKP={peak['BKP_bounded_pair_soft']:.2f}。三个 seed 均保留，完整最高峰日期、峰时偏差及幅度见 CSV。

预设浓度全部门槛通过：**{gate['training_screen_repaired']}**；本轮不自动替换 C，未宣布解决局地峰问题。

## 识别诊断结果

{ctable}
正偏离基率为 8/1089≈0.735%。AP 是概率排序指标，不是命中率；Brier 和 log loss 对照使用各折训练类别频率。完整负偏离、普通类、两固定阈值、三 seed、逐折及逻辑回归结果见根目录 probe_* CSV。正例只有 8 日，结论对单日很敏感。

预设“可进入后续专家实验”的识别门槛全 seed 通过：**{pg['pass_all']}**。即使未通过，也只能说本轮给定模型及输入未获得足够稳定的识别证据，不能证明这些输入绝对不可预测。

## 重新组织后的实验路线

1. **数据身份与任务口径**：保留日尺度当天估计；目标标签称最终表参考值；固定城市、日期、量纲、滞后来源。把原始/插补来源核验作为单独证据，不能擅自认定极端点是错误后删除。
2. **区域共同变化**：使用 B0 和已冻结 C 作为强基线；此部分回答共同污染过程能估计到什么程度。
3. **局地偏离是否可识别**：先时间外分类诊断和全部局地尾日评估。若概率识别不过关，不继续放大残差或训练仅 3–5 点的极端专家。
4. **局地幅度与稳健修正**：只有识别有证据才另行冻结专家方案；校正必须对低支持输入控制影响，同时检查正、负偏离和普通日误报。此次有界配对是这一层的局部修复尝试。
5. **物化与 GAN 消融**：在同一可用下游上，分别比较无扩充、无物化 GAN、物化 GAN，且每个训练折单独拟合、历史窗不跨切分。生成数量不能代替真实独立过程数量。当前分类和校正没有新 GAN；输入文件名中的 CTGAN 指上游插补，不能当作本轮扩充收益。
6. **统一验收**：整体/普通/高值、全部局地尾日、漏报/误报、峰时及幅度同时报告。历史折上的改进只作探索；完成路线冻结后才考虑新的未使用评价数据，本轮没有打开外层测试。

DI=BLH×WS；RI_proxy=NO₂+MDA8。MDA8 与日均 O₃ 不是同一统计口径，RI 只是代理。原专利的生成分布协方差约束和本轮校正头条件斜率软先验不是同一约束；后者也不保证整体预测对某因子单调。

## 文献对照及采用边界

- [SMOGN，Branco 等，2017](https://proceedings.mlr.press/v74/branco17a.html)：针对不平衡回归的数据预处理。它支持把增强作为消融因素，不证明少量本地极端样本可被无限复制为独立信息。
- [DIR，Yang 等，ICML 2021](https://proceedings.mlr.press/v139/yang21m.html)及[作者代码](https://github.com/YyzHarry/imbalanced-regression)：平滑标签和特征分布。原作者实现的 FDS 用标签统计训练，推理不接收测试标签。当前不重复已失败的简单加权，也未声称复现 FDS。
- [SER，Rashiwa 与 Branco，2026](https://proceedings.mlr.press/v318/rashiwa26a.html)及[作者代码](https://github.com/srash007/Segmentation-Expert-Mixture-Regularization)：分段专家与平滑衔接。结合此前代码核查，按全局均值估计路由可能继续漏掉被均值压低的尾部；因此这里先检查可观测输入的尾部识别，未照搬或包装为创新。
- [uEMEP，Denby 等，2020](https://gmd.copernicus.org/articles/13/6303/2020/)：区域与局地贡献分开处理依靠排放代理、输送模型及局地比例。我们的邻城均值是统计基准，不能称为真实区域背景或源解析结果。若现有日表无法稳定辨识局地事件，优先补充同期站点/小时浓度、排放活动或可追溯的本地观测；仅扩充现有日表不能保证补回缺失信息。

本轮独立复核从封顶 CSV 重建特征，重放全部 42 个模型，复算概率、校正前向、目标函数、最优性与事件指标。没有新增审计拟合。详细记录见 audit_receipt.json。
'''
    (rep/'实验重梳理与本轮结论.md').write_text(text,encoding='utf-8')
    (rep/'文件记录.json').write_text(json.dumps({p.name:sha(p) for p in rep.iterdir() if p.is_file()},ensure_ascii=False,indent=2),encoding='utf-8')
    print(table);print(ctable);print('classifier_gate',pg['pass_all'],'repair_gate',gate['training_screen_repaired'])
if __name__=='__main__':main()
