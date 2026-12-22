"""Figures and candid report from all fixed seeds; no fitting or label editing."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
ROOT=Path(__file__).resolve().parent;O=ROOT/'outputs/tabpfn_local_increment_20261020';R=O/'report';R.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'ps.fonttype':42})
D=pd.read_csv(O/'all_daily_predictions.csv',float_precision='round_trip');D['date']=pd.to_datetime(D.date)
M=pd.read_csv(O/'three_seed_means.csv').set_index('arm');F=pd.read_csv(O/'fold_metrics.csv')
ARMS=['C_oof_simplex','PFN_R_increment','PFN_P_softphysics'];COLORS=['#777777','#2879a3','#b36537'];LABELS=['原组合','TabPFN 局地增量','增量 + 物化软约束']
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(R/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
def panel(ax,date,letter,days):
    t=pd.Timestamp(date);g=D[(D.date>=t-pd.Timedelta(days=days))&(D.date<=t+pd.Timedelta(days=days))]
    y=g.groupby('date').observed_pm25.first();ax.plot(y.index,y.values,'o-',color='#222222',lw=1.3,ms=3,label='数据集值',zorder=4)
    for arm,color,label in zip(ARMS,COLORS,LABELS):
        z=g[g.arm==arm].groupby('date').predicted_pm25.agg(['mean','min','max']);ax.plot(z.index,z['mean'],color=color,lw=1.2,label=label)
        ax.fill_between(z.index,z['min'],z['max'],color=color,alpha=.15,linewidth=0)
    ax.axvline(t,color='#999999',ls=':',lw=.7);ax.set_title(f'({letter}) {date}',loc='left',fontsize=11)
    ax.set_xticks([t-pd.Timedelta(days=days),t,t+pd.Timedelta(days=days)]);ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.spines[['top','right']].set_visible(False);ax.set_ylim(bottom=0);ax.margins(x=.03)
    return g
fig,axes=plt.subplots(1,3,figsize=(10.2,3.0),layout='constrained')
for ax,date,letter in zip(axes,['2018-12-01','2019-09-21','2021-01-05'],'abc'):
    panel(ax,date,letter,4);ax.set_ylim(0,300);ax.set_xlabel('日期（月–日）')
axes[0].set_ylabel('PM₂.₅ / (μg·m⁻³)')
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False,fontsize=9)
save(fig,'三个年度最高峰对照')
tail=pd.read_csv(O/'all_eight_local_excursions.csv');dates=sorted(tail.date.unique());assert len(dates)==8
fig,axes=plt.subplots(2,4,figsize=(11.5,5.3),layout='constrained')
for ax,date,letter in zip(axes.flat,dates,'abcdefgh'):panel(ax,date,letter,3)
for ax in axes[:,0]:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)')
for ax in axes[-1]:ax.set_xlabel('日期（月–日）')
fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False,fontsize=9)
save(fig,'全部八个局地突增日')
names={'C_oof_simplex':'原组合','B0_neighbour_mean':'邻城均值','PFN_D_direct':'TabPFN 直接估计','PFN_R_increment':'TabPFN 局地增量','PFN_A_calibrated':'增量 + 无约束校正','PFN_P_softphysics':'增量 + 物化软约束'}
rows=['C_oof_simplex','B0_neighbour_mean','PFN_D_direct','PFN_R_increment','PFN_A_calibrated','PFN_P_softphysics']
table=['| 方法 | 整体 RMSE | 高值日 RMSE | 普通日 RMSE | 漏报过程 | 误报过程 |','|---|---:|---:|---:|---:|---:|']
for k in rows:
    v=M.loc[k];table.append(f'| {names[k]} | {v.rmse_all:.3f} | {v.rmse_high:.3f} | {v.rmse_clean:.3f} | {v.n_missed_events:.2f} | {v.n_false_predicted_events:.2f} |')
texts='''# 小样本新模型对照：本轮结论

改用 TabPFN v2 已完成一轮。局地增量模型减少了漏报，但整体误差和误报没有同时改善；最难的 2019-09-21 峰值仍未恢复。本轮不替换原组合，不宣布问题解决。

## 为什么换方法

已有组合受各基础模型预测范围限制。所有专家都低估时，调组合权重无法生成足够大的局地增量。此次检验一种不同的学习器：用预训练表格模型，根据长沙当天环境、历史浓度和邻城当天浓度，估计长沙超过或低于邻城均值的部分。原组合只是参考对照，不是新模型的预测上限。

采用 Hollmann 等发表于 Nature 的 TabPFN v2 作者代码及公开权重。Built with TabPFN。它在本实验中保持预训练权重不变，fit 将本折历史最终表样本作为推理上下文；这些行包含上游插补可能，不能都称为经核实的原始实测。这里不是从零训练 Transformer，也不是 GAN 扩充。21 次上下文拟合（直接模型9次、增量模型12次，含更早的2017年OOF），另有18次终端校正拟合。

直接估计、局地增量、增量加无约束校正、增量加物化软约束四组先固定再运行。软约束组为预先指定主方案；不能事后改称表现最好的组是主方案。

## 完整结果

'''+ '\n'.join(table)+'''

单位 μg/m³；高值日按本实验 >75 划分，不等同于“重污染”等级。数值为三个固定 seed 的指标均值；邻城均值是一个确定性预测器。1089 个日期、122 个高值日、54 个污染过程，三个 seed 不是三倍独立样本。RMSE 先合并各折逐日平方误差，再开方，未平均各年份 RMSE。

局地增量相比原组合：总体 RMSE 8.313→8.378，高值日 18.344→18.343（几乎不变），普通日 5.947→6.050。漏报由12.33降至8.33，但误报由6.00升至9.33。物化软约束相比同架构无约束校正略降整体/高值误差，仍未超过原组合；软约束不能凭空提供缺失的局地信息。

## 哪些峰值改善，哪些仍失败

- 2019-09-21：数据值196.04；原组合63.91，局地增量58.58，加软约束51.87。三seed都未识别这一污染过程，问题不是简单的一天错位。
- 2021-01-05：数据值187.80；原组合179.70，局地增量189.65，加软约束189.08，三seed的最高峰日期均正确。
- 2018-12-01：数据值265.40；原组合261.18，局地增量281.00，加软约束281.66，日期正确但幅度过高。
- 2018-11-30、2019-11-05/06、2021-02-11 的局地增量有所改善；2018-12-26、2019-08-22、2019-09-21 没有改善。全部8日均保留在图表与总体评价中。

![三个年度最高峰](三个年度最高峰对照.png)

图中实线为三seed均值，阴影为seed最小—最大值，不是置信区间。黑色数据集值未经修正，未平移任何曲线。各seed日期、幅度、全部事件配对和漏报/误报见根目录CSV。

## 现在应如何理解实验

一是区域共同污染过程已经较好估计，新增学习器能够恢复部分局地增量；二是少数局地孤立峰在可用输入中仍缺少可稳定识别的信号。这是本轮结果支持的诊断，不是“任何模型都不可能预测”的证明。三是最终表缺少逐单元格插补标记和日均聚合规则，三个困难日期的来源仍未核实；不能将其确定为异常，更不能删除后宣称效果提高。

原来的“不断扩大模型/增权就能把所有点推到1:1线两侧”思路不成立。本轮新学习器打破了原组合的数学上限，但没有恢复那个孤立峰。继续提升必须增加能够解释局地过程的可核验信息，或重建有明确日均规则和真实观测标记的数据链，而不能靠这几个评价日期反复调系数。

## 保留的科学与评价边界

当天估计任务允许使用邻城当天浓度，不代表提前一天预测。训练和评价仅使用2015-03-08至2021-02-21的已封顶数据，三折间隔7天，未读取后续验证期或外层测试。2017年及更早的OOF预测只用于随后年份的校正。评价年份已反复探索，不属于盲测。

RI=NO₂+MDA8仅为代理；MDA8与日均O₃并不等同。软约束限制的是新增线性校正项的方向倾向，不能解释为整个黑箱单调、化学守恒或完全复现交底书中的GAN协方差约束。本轮无新增GAN、无新合成行；历史GAN和结果保留。预处理脚本缺失按用户要求不再作为等待条件，但来源不确定性仍存在。

模型复算、独立原始CSV重建、训练日期边界与评价算法交叉核验记录见 audit_receipt.json 和 scorer_crosscheck.csv。使用本地 timegan 的 Python 3.12.12 / PyTorch 2.9.1+cu130，以及工作目录隔离的TabPFN 2.0.9依赖；未改变原Anaconda环境。保留数值复算失败记录，未修改预测或不断放宽验收阈值。最终核验状态见下方补充。

TabPFN 是已有方法，不能作为本研究原创算法。物化先验与区域—局地分解的组合是否形成有效贡献，需要后续严格消融和独立评价支持，本轮尚不足以证明。

参考：
- [Hollmann et al., Accurate predictions on small data with a tabular foundation model, Nature (2025)](https://doi.org/10.1038/s41586-024-08328-6)
- [作者实现](https://github.com/PriorLabs/TabPFN)
- [v2回归模型与许可](https://huggingface.co/Prior-Labs/TabPFN-v2-reg)
'''
if (O/'audit_receipt.json').exists():
    au=json.loads((O/'audit_receipt.json').read_text(encoding='utf-8'))
    texts+=f"\n## 最终复算状态\n\n复算总体验收：{au['verified']}。数据与终端校正检查：{au['data_and_meta_checks_passed']}。21个模型全部复算；保存模型预测最大差异{au['maximum_saved_model_replay_difference']:.6f} μg/m³，单独查询最大差异{au['maximum_query_isolation_difference']:.6f} μg/m³。0.02阈值未调整；若超限，结果仅作探索并保留失败状态，不能称为全部核验通过。变换前后的逐日输出保留在audit_replayed_predictions中。\n"
(R/'本轮结论.md').write_text(texts,encoding='utf-8')
print(R)
