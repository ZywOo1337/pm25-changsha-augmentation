"""Complete-date reporting of the frozen information experiment; no training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent
O=ROOT/'outputs/copollutant_information_20261020'
R=O/'report';R.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'ps.fonttype':42})
D=pd.read_csv(O/'all_daily_predictions.csv',float_precision='round_trip');D['date']=pd.to_datetime(D.date)
M=pd.read_csv(O/'three_seed_means.csv').set_index('arm')
F=pd.read_csv(O/'fold_metrics.csv')
ARMS=['C_oof_simplex','Q68_coverage','E83_copollutants','E83_P_softphysics']
COLORS=['#777777','#9185a7','#24779a','#c16b38']
LABELS=['原组合','仅新增覆盖率','新增污染物','新增污染物 + 软约束']
NAMES=dict(zip(ARMS,LABELS))|{'B0_neighbour_mean':'邻城均值','L56_local':'原局地直接模型','L56_residual':'原局地增量模型','E83_A_calibrated':'新增污染物 + 无约束校正'}

def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(R/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

def panel(ax,date,letter,days=4):
    t=pd.Timestamp(date);g=D[(D.date>=t-pd.Timedelta(days=days))&(D.date<=t+pd.Timedelta(days=days))]
    y=g.groupby('date').observed_pm25.first()
    ax.plot(y.index,y,'o-',color='#222222',lw=1.4,ms=3,label='数据集值',zorder=5)
    for arm,color,label in zip(ARMS,COLORS,LABELS):
        z=g[g.arm.eq(arm)].groupby('date').predicted_pm25.agg(['mean','min','max'])
        ax.plot(z.index,z['mean'],color=color,label=label,lw=1.2,ls='--' if arm=='Q68_coverage' else '-')
        ax.fill_between(z.index,z['min'],z['max'],color=color,alpha=.12,linewidth=0)
    ax.axvline(t,color='#999999',ls=':',lw=.7)
    ax.set_title(f'({letter}) {date}',loc='left',fontsize=10)
    ax.set_xticks([t-pd.Timedelta(days=days),t,t+pd.Timedelta(days=days)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.spines[['top','right']].set_visible(False);ax.set_ylim(bottom=0);ax.margins(x=.03)

fig,axes=plt.subplots(1,3,figsize=(10.8,3.1),layout='constrained')
fig.suptitle('长沙 PM₂.₅ 当天浓度估计',fontsize=11)
peak_dates=['2018-12-01','2019-09-21','2021-01-05']
for ax,date,letter in zip(axes,peak_dates,'abc'):
    panel(ax,date,letter);ax.set_ylim(0,300);ax.set_xlabel('日期（月–日）')
axes[0].set_ylabel('PM₂.₅ / (μg·m⁻³)')
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False,fontsize=8.5)
save(fig,'三个年度最高峰对照')

tail=pd.read_csv(O/'all_eight_local_excursions.csv');dates=sorted(tail.date.unique());assert len(dates)==8
fig,axes=plt.subplots(2,4,figsize=(11.6,5.6),layout='constrained')
for ax,date,letter in zip(axes.flat,dates,'abcdefgh'):panel(ax,date,letter,3)
for ax in axes[:,0]:ax.set_ylabel('PM₂.₅ / (μg·m⁻³)')
for ax in axes[-1]:ax.set_xlabel('日期（月–日）')
fig.legend(handles,labels,loc='outside lower center',ncol=5,frameon=False,fontsize=8.5)
save(fig,'全部八个局地突增日')

fig,axes=plt.subplots(1,3,figsize=(10.2,3.3),layout='constrained')
for ax,arm,letter in zip(axes,['C_oof_simplex','E83_copollutants','E83_P_softphysics'],'abc'):
    g=D[D.arm.eq(arm)].groupby('date').agg(y=('observed_pm25','first'),p=('predicted_pm25','mean'))
    high=g.y>75
    ax.scatter(g.loc[~high,'y'],g.loc[~high,'p'],s=8,color='#aaaaaa',alpha=.5,edgecolors='none')
    ax.scatter(g.loc[high,'y'],g.loc[high,'p'],s=18,facecolors='none',edgecolors='#236f91',linewidths=.7)
    ax.plot([0,300],[0,300],'--',color='#444444',lw=.8)
    ax.set(xlim=(0,300),ylim=(0,300),xlabel='数据集值 / (μg·m⁻³)',title=f'({letter}) {NAMES[arm]}')
    ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('估计值 / (μg·m⁻³)')
save(fig,'完整评价期散点对照')

rows=['C_oof_simplex','B0_neighbour_mean','L56_residual','Q68_coverage','E83_copollutants','E83_A_calibrated','E83_P_softphysics']
table=['| 方法 | 整体 RMSE | 高值日 RMSE | 普通日 RMSE | 漏报过程 | 误报过程 | 峰时加权代价 |','|---|---:|---:|---:|---:|---:|---:|']
for k in rows:
    v=M.loc[k];table.append(f'| {NAMES[k]} | {v.rmse_all:.3f} | {v.rmse_high:.3f} | {v.rmse_clean:.3f} | {v.n_missed_events:.2f} | {v.n_false_predicted_events:.2f} | {v.weighted_timing_cost:.3f} |')
peak_table=['| 日期 | 数据集值 | 原组合 | 仅新增覆盖率 | 新增污染物 | 新增污染物 + 软约束 |','|---|---:|---:|---:|---:|---:|']
for date in dates:
    g=D[D.date.eq(date)];v=g.groupby('arm').predicted_pm25.mean()
    peak_table.append('| '+date+f' | {g.observed_pm25.iloc[0]:.2f} | '+' | '.join(f'{v[a]:.2f}' for a in ARMS)+' |')
annual=F[['fold','seed','arm','peak_date','maximum_prediction_date','highest_event_matched','highest_event_offset_days']].copy()
annual.to_csv(R/'逐种子年度峰日核对.csv',index=False)
coverage=pd.read_csv(O/'daily_copollutants.csv')
coverage.groupby(['city','pollutant']).agg(n=('available','size'),available_days=('available','sum'),available_fraction=('available','mean')).to_csv(R/'新增数据覆盖.csv')
available=coverage.groupby('date').available.all()
diag=[]
for (arm,seed),g in D.groupby(['arm','seed']):
    complete=g.date.dt.strftime('%Y-%m-%d').map(available).to_numpy(bool)
    for name,mask in [('全部日期',np.ones(len(g),bool)),('三地气体资料完整',complete),('至少一地气体资料不足',~complete),('高值日',g.observed_pm25.to_numpy()>75),('大于150',g.observed_pm25.to_numpy()>150)]:
        z=g.iloc[np.flatnonzero(mask)];e=z.predicted_pm25-z.observed_pm25
        diag.append(dict(arm=arm,seed=seed,group=name,n=len(z),rmse=np.sqrt(np.mean(e**2)),bias=e.mean(),mae=abs(e).mean(),under_fraction=(e<0).mean()))
pd.DataFrame(diag).to_csv(R/'覆盖分层与高值偏差_逐种子.csv',index=False)
pd.DataFrame(diag).groupby(['arm','group']).mean(numeric_only=True).drop(columns='seed').to_csv(R/'覆盖分层与高值偏差_三种子均值.csv')
dec=json.loads((O/'screening_decision.json').read_text());au=json.loads((O/'audit_receipt.json').read_text())
text='''# 新增共污染物信息：固定对照结果

地点为长沙，株洲和湘潭作为同期邻城输入。本轮检验原表缺少独立共污染物信息是否限制局地峰值估计。保持原目标、原时间划分和三个种子不变，新增 CO、SO₂、NO₂、日均 O₃，再与“仅新增资料覆盖率”比较。没有重新调树参数或选择有利日期。

## 完整评价

'''+ '\n'.join(table)+'''

单位 μg/m³；1089 个评价日期、122 个 >75 的高值日、54 个过程。先合并三折逐日平方误差再开方，表为三个种子的指标均值；邻城均值为确定性预测器。高值日是研究分组，不等同于重污染等级。三个种子不是三倍独立样本。

## 全部八个局地正增量日

'''+ '\n'.join(peak_table)+'''

局地正增量日按此前固定的“长沙目标减邻城均值 >25”定义，未按新结果筛选。年度峰日、各事件匹配、幅度、漏报误报保留在 fold_metrics.csv 和 event_metrics.csv。图中线为三个种子均值，阴影为最小—最大范围，不是置信区间；散点图为三种子均值，每个日期一个点，指标表则是逐种子指标均值，两者口径有区别。

## 方法与边界

公开小时资料覆盖2015-03-01至2021-02-21共2185天，2179个文件可解析，6天请求或解析失败照实保留。按原始文件日期00至23小时计算日均，至少20个有效小时才输入浓度；否则仅以该折训练期中位数填充，并保留覆盖比例。20小时是本轮预先固定的计算规则，不是对资料官方有效性的认证。

原56项输入、原目标全部保留。Q68仅增加12项小时覆盖比例；E83再增加三地12项气体均值及3项NO₂日均+O₃日均。CO单位mg/m³，其他气体µg/m³，CO未加入RI。没有新增长沙当天PM₂.₅、AQI或PM₁₀输入。残差目标为长沙减同期邻城PM均值。

三个年份分别以2018/2019/2020年3月开始评价，训练与评价间空7天；最晚日期2021-02-21。三个固定种子42、2026、3407。21次固定CatBoost拟合，另18次更早年份OOF校正；无新增GAN拟合、无新增合成样本。历史GAN结果保留。这轮是新增信息的可行性消融，不是完整专利路线重新训练。

主方案为E83_P_softphysics。它在过去OOF预测上增加线性化学环境校正，对NO₂、DI、RI系数施加预先固定的软方向惩罚。约束只作用于新增校正项，不保证整个模型单调、化学守恒或完整复现专利的GAN协方差约束。RI仍是经验指标；日均NO₂+日均O₃改善了统计定义，但不能等同完整光化学机制。原56项中的NO₂+MDA8代理仍保留。

2019-09-21三地新资料均只有5小时，不能作为完整日均；因此无法期待本轮为该日补齐真实环境过程。原表插补标记、聚合规则仍未知，原目标与档案00—23小时窗口可能不一致；未根据结果改成06小时窗口，未平移曲线、替换目标、删除困难日期。当前任务是当天估计，不是提前一天预报。

三个正式评价折的训练期分别只有22、25、29个“长沙超过邻城均值25 µg/m³”的日期，超过50的只有3、3、5个。稀缺的是局地大幅偏离邻城的案例，不仅仅是高浓度日总数。新增信息是否有效与换模型/加权是不同的问题；资料缺测与样本少可以解释训练困难，但不能据此断言任意模型均不可能估计，也不能认定原目标必然错误。完整日期/资料充分/资料不足/高值的分层偏差见覆盖分层与高值偏差CSV，所有分层诊断均未改变主评价集合。

这些历史评价年份已多次探索，属于开发性验证，不能称作盲测或据此宣称创新已成立。新增资料是第三方归档的监测平台数据，并非本实验重新核实的官方日均发布值。

资料来源：[全国城市空气质量实时发布平台数据归档](https://quotsoft.net/air/)。使用小时O₃自行聚合；未将档案O₃_24h（日最大值）误作日均。

## 核验

'''+f"完整验收门槛通过：{dec['passed']}。独立数据与模型复算通过：{au['verified']}。21个树模型JSON独立前向复算、18个校正模型复算；树模型最大差异{au['maximum_forward_error']:.3g} µg/m³。原始文件校验和、26220个城市—变量—日期聚合、训练期填充、当日目标不进入输入、时间边界均核对。具体门槛结果见screening_decision.json；未根据新结果降低门槛。\n"
(R/'本轮完整结果.md').write_text(text,encoding='utf-8')
receipt={'round_completed':True,'input_and_model_audit_passed':au['verified'],'screening_passed':dec['passed'],'adopted':False,'problem_solved':False,'tree_fits':21,'meta_fits':18,'new_GAN_fits':0,'target_changes':0,'max_date':'2021-02-21','figures':['三个年度最高峰对照','全部八个局地突增日','完整评价期散点对照'],'notes':'See separate evidence-based conclusion; no model adoption from plotting.'}
(O/'本轮交付核验.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(R)
