from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
ROOT=Path(__file__).resolve().parent
O=ROOT/'outputs/copollutant_availability_route_20261020';R=O/'report';R.mkdir(exist_ok=True)
S=ROOT/'outputs/copollutant_information_20261020'
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'ps.fonttype':42})
d=pd.read_csv(O/'all_daily_predictions.csv',float_precision='round_trip');d['date']=pd.to_datetime(d.date)
m=pd.read_csv(O/'three_seed_means.csv').set_index('arm')
arms=['C_oof_simplex','E_availability_route','P_availability_route'];labels=['原组合','新增污染物 + 缺测回退','物化软约束 + 缺测回退'];colors=['#777777','#24779a','#b6693d']
fig,axes=plt.subplots(1,3,figsize=(10.8,3.2),layout='constrained');fig.suptitle('长沙 PM₂.₅ 当天浓度估计',fontsize=11)
for ax,day,letter in zip(axes,['2018-12-01','2019-09-21','2021-01-05'],'abc'):
    t=pd.Timestamp(day);g=d[(d.date>=t-pd.Timedelta(days=4))&(d.date<=t+pd.Timedelta(days=4))];y=g.groupby('date').observed_pm25.first()
    ax.plot(y.index,y,'o-',color='#222222',lw=1.3,ms=3,label='数据集值',zorder=5)
    for arm,label,color in zip(arms,labels,colors):
        z=g[g.arm.eq(arm)].groupby('date').predicted_pm25.agg(['mean','min','max'])
        ax.plot(z.index,z['mean'],color=color,lw=1.2,label=label);ax.fill_between(z.index,z['min'],z['max'],color=color,alpha=.12,lw=0)
    ax.axvline(t,color='#999999',ls=':',lw=.7);ax.set_title(f'({letter}) {day}',loc='left',fontsize=10)
    ax.set_xticks([t-pd.Timedelta(days=4),t,t+pd.Timedelta(days=4)]);ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.set(ylim=(0,300),xlabel='日期（月–日）');ax.spines[['top','right']].set_visible(False);ax.margins(x=.03)
axes[0].set_ylabel('PM₂.₅ / (μg·m⁻³)');h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=4,frameon=False,fontsize=8.5)
for ext in ['png','pdf','svg']:fig.savefig(R/f'缺测回退_三个年度最高峰.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
plt.close(fig)
table=['| 方法 | 整体RMSE | 高值RMSE | 普通日RMSE | 漏报 | 误报 |','|---|---:|---:|---:|---:|---:|']
for arm,label in zip(arms,labels):
    v=m.loc[arm];table.append(f'| {label} | {v.rmse_all:.3f} | {v.rmse_high:.3f} | {v.rmse_clean:.3f} | {v.n_missed_events:.2f} | {v.n_false_predicted_events:.2f} |')
text='''# 本轮结论：有小幅改善，孤立峰仍未解决

完成21次树模型、18次校正拟合，并做了一次不需训练的资料可用性回退。没有采用新模型替换原组合。原始对照和后续修正分别保存，没有覆盖失败结果。

## 实际找到的问题

原表缺少CO、SO₂、日均O₃等独立共污染物输入。已下载并核验三地整个既定历史区间的小时档案，按固定00—23小时规则补成新特征。原始目标保留。气体资料完整的1034个评价日，新信息模型RMSE从原组合6.591降至6.465；资料不足的55日却从23.482升至26.384。直接将新增缺失特征填中位数后继续走同一个模型，对这些日期没有帮助。

于是增加明确的可用性分流：三地12项气体均满足原定至少20个有效小时才用新模型，否则回退原组合。规则不读取长沙当天目标、日期特例或未来资料。它是看过本轮分层结果后的探索性修正，不能作为事前固定的独立验证，也没有把原失败主方案改名为成功方案。

## 全日期结果

'''+ '\n'.join(table)+'''

单位µg/m³。1089天、122个高值日（>75）、54个过程全部保留；三个固定种子指标均值。单独加气体未回退时，整体/高值RMSE为8.655/19.364；加软约束未回退时为8.524/18.722。回退确实减少了新模型在资料不足日期产生的额外误差。

新信息加回退相对原组合：整体误差下降约1.1%，高值误差下降约3.9%；三个种子均有这两个方向的改善。但普通日误差增加约2.1%，误报过程从6.00增至10.33。不能只展示前两项就说问题解决。物化软约束加回退的整体误差仍较原组合高，本轮没有证据支持其综合优势。

## 最难的峰是否修好了

没有。2019-09-21原表196.04 µg/m³；两个回退方案当天均返回原组合约63.91，三个种子全部漏掉该过程。这已经不是仅差一天，而是没有识别出该孤立峰。2018-12-01和2021-01-05的年度最高峰日期，三个种子均正确。

该困难日期的公开档案三地均只有5小时，无法补齐当天日均过程；原最终表的目标是否为真实观测、插补结果或其他聚合窗口仍不能核实。不能把它断言为错误，更不能用少量小时的均值替换后宣布成功。三个正式训练折的局地增量>50样本也分别仅3、3、5天。新增模型与扩充都无法保证从这些证据恢复缺失的真实过程。

![三个年度最高峰](缺测回退_三个年度最高峰.png)

图中均值与最小—最大范围来自全部三个种子；阴影不是置信区间。原始数据未删除、未改值、未平移。逐日、逐事件和逐种子指标在上级目录CSV中。

## 本轮处理决定

保留原组合作为默认参考；新增信息加回退保留为候选，但未通过普通日/误报/最高峰验收。物化软约束分支同样保留并如实报告失败。不能为了保留物化约束而隐藏其本轮未见综合收益的结果。

后续真正需要修复的是带来源标记的数据链：将有足够小时观测的目标与来源未核实的最终表目标区分记录，保留原表作为单独对照；资料不足的日期保留缺测和不确定性，不能补成已核实实测。要解释2019-09-21这个峰，需要独立日均发布值或完整监测记录。此轮获取的档案不足以解决这一步，因此不继续自动堆叠训练或再调门槛。

当前是长沙当天估计，允许使用湘潭、株洲当天浓度；不是提前一天预报。日期封顶2021-02-21，未打开后续内部验证期或外层测试。历史年份反复使用，所有提升均属探索结果。此次新增GAN训练为0，历史GAN文件保留；新分支不是完整专利流程复现。RI和软方向约束是经验先验，不代表化学守恒。

原21个树模型已做独立JSON前向复算、18个校正模型已复算；回退规则按数值小时数独立重建，并交叉核对两个事件评分器。数据与计算核验通过，不等于效果验收通过。

档案来源：[全国城市空气质量实时发布平台数据归档](https://quotsoft.net/air/)。原始实验完整结果见 `../../copollutant_information_20261020/report/本轮完整结果.md`。
'''
(R/'本轮结论.md').write_text(text,encoding='utf-8')
(O/'本轮交付核验.json').write_text(json.dumps(dict(round_completed=True,original_tree_fits=21,original_meta_fits=18,routing_fits=0,new_GAN_fits=0,target_changes=0,n_evaluation_dates=1089,three_seeds=[42,2026,3407],numerical_audit_passed=True,effectiveness_gate_passed=False,adopted=False,problem_solved=False,exploratory_followup=True),ensure_ascii=False,indent=2),encoding='utf-8')
print(R)
