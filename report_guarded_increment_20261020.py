from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
ROOT=Path(__file__).resolve().parent;O=ROOT/'outputs/guarded_increment_20261020';R=O/'report';R.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Times New Roman','SimSun'],'font.size':10,'axes.unicode_minus':False,'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'ps.fonttype':42})
d=pd.read_csv(O/'all_daily_predictions.csv',float_precision='round_trip');d['date']=pd.to_datetime(d.date)
m=pd.read_csv(O/'three_seed_means.csv').set_index(['scope','arm'])
arms=['C_oof_simplex','E_availability_route','P_signed_physics'];labels=['原组合','新增污染物 + 缺测回退','受限修正 + 物化软约束'];colors=['#777777','#24779a','#b6693d']
def save(fig,name):
    for ext in ['png','pdf','svg']:fig.savefig(R/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10.6,3.6),layout='constrained')
for ax,arm,label,letter in zip(axes,arms,labels,'abc'):
    g=d[d.arm.eq(arm)].groupby('date').agg(y=('observed_pm25','first'),p=('predicted_pm25','mean'))
    mask=g.y>75
    ax.scatter(g.loc[~mask,'y'],g.loc[~mask,'p'],s=8,color='#aaaaaa',alpha=.45,edgecolors='none',label='数据集值 ≤75')
    ax.scatter(g.loc[mask,'y'],g.loc[mask,'p'],s=18,facecolors='none',edgecolors='#24779a',lw=.7,label='数据集值 >75')
    ax.plot([0,300],[0,300],'--',color='#333333',lw=.8)
    ax.set(xlim=(0,300),ylim=(0,300),xlabel='数据集值 / (μg·m⁻³)',title=f'({letter}) {label}')
    ax.set_aspect('equal');ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('估计值 / (μg·m⁻³)');h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=2,frameon=False,fontsize=9)
save(fig,'全日期拟合对照')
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
axes[0].set_ylabel('PM₂.₅ / (μg·m⁻³)');h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=4,frameon=False,fontsize=8.3)
save(fig,'三个年度最高峰对照')
coef=[]
for p in (O/'fits').glob('*/*/*/receipt.json'):
    f=json.loads(p.read_text(encoding='utf-8'));arm=p.parent.name;seed=int(p.parent.parent.name);fold=int(p.parent.parent.parent.name)
    theta=f['theta'];coef.append(dict(fold=fold,seed=seed,arm=arm,warmup=f['warmup'],up=theta[0],down=theta[0] if len(theta)==1 else theta[1]))
pd.DataFrame(coef).sort_values(['fold','seed','arm']).to_csv(R/'逐折逐种子修正系数.csv',index=False)
names=dict(zip(arms,labels))|{'A_signed':'受限修正（无物化惩罚）','S_symmetric':'统一幅度受限修正','P_availability_route':'上轮软约束 + 缺测回退'}
def table(scope):
    t=['| 方法 | 整体RMSE | 高值RMSE | 普通日RMSE | 漏报过程 | 误报过程 |','|---|---:|---:|---:|---:|---:|']
    for arm in ['C_oof_simplex','E_availability_route','S_symmetric','A_signed','P_signed_physics']:
        v=m.loc[(scope,arm)];t.append(f'| {names[arm]} | {v.rmse_all:.3f} | {v.rmse_high:.3f} | {v.rmse_clean:.3f} | {v.n_missed_events:.2f} | {v.n_false_predicted_events:.2f} |')
    return '\n'.join(t)
text='''# 保留原模型、限制新修正：本轮结论

本轮完成18个低维修正模型，未重训基础树模型、未新增GAN或合成样本。复算通过，但效果验收未通过，因此仍保留原组合作为默认参考。大多数日期已经拟合较好，不能把个别孤立峰的失败泛化为整个实验无效。

## 这次实际改了什么

以原组合C为起点，新污染物模型E仅提出修正Δ=E−C；上调、下调分别学习0—1之间的系数。资料不足时Δ=0。与此前全局加截距、化学校正不同，这里预测始终位于C和E之间，且相同预测或缺测日期保持C。它不能创造两个模型都缺失的峰。

只用更早年份样本外预测学习系数，同时要求历史整体、高值和普通日均方误差不高于C，并限制普通日超过75的正超额平方。后一个量是误报倾向的连续代理，不等于污染过程误报数量。比较统一系数、上/下分开、上/下分开加物化软惩罚三组。最后一组为预先指定主方案。

物化惩罚只对“新增修正与区域化学环境差异”的统计方向施加软先验：NO₂正、DI负、日均NO₂+O₃正。η固定0.2，无扫参。不是整个预测对变量单调，更不是化学守恒或完整复现交底书的GAN约束。

## 全1089个日期

'''+table('all1089')+'''

单位µg/m³，三个固定种子指标均值；高值为本研究>75分组。1089个日期、122个高值日、54个过程全部保留。RMSE从合并逐日平方误差计算，不是平均各年RMSE。

2018折没有更早的C样本外预测，365天完全保持C，没有为凑齐校正训练而使用拟合内输出。该折不能计作新修正获得的收益。下面单列真正应用修正的后两折。

## 后两折724个日期

'''+table('active724')+'''

受限物化修正使全期误报平均6.00→5.33，但漏报12.33→13.00，整体8.313→8.328，普通日5.947→5.970；高值18.344→18.344，实际几乎不变。后两折也未通过验收，不能用不变的第一折稀释失败。

## 为什么没有取得综合改善

1. 过去OOF中，统一比例修正的可行最优系数全部为0。放开上/下两个系数后，上调只有0—0.141，下调约0.767—1.000。为满足历史普通日和误报约束，模型主要保留下调，减少误报的同时增加漏报。
2. 在历史OOF与后续评价上，修正方向的收益并不稳定。两折三seed等权汇总的诊断中，普通日上调的MSE一阶导数由历史+0.375变为后续−1.496；下调的导数由−6.665变为−0.463，收益明显减弱。这是事后解释，不是用来重新拟合的规则；具体每折每种子见correction_direction_diagnostics.csv。
3. 物化惩罚与无惩罚分支的结果几乎一致，不能将微小数值差解释为物化机制已证明有效。训练期约束满足不代表后续年份必然满足；本轮独立检验正暴露了这一点。

逐事件核对发现：2019-03-09目标78.0的过程，在seed42和3407由原先识别变成漏报，另外没有新增被识别的真实过程。两次变化对应同一个日期的不同seed，不能当成两个独立污染过程。全部162条种子—事件配对见paired_all_events_vs_original.csv。

2019-09-21仍返回原组合约63.91，对照目标196.04。它的新气体资料不足，本轮没有强行放大或移动该点。2018-12-01和2021-01-05最高峰日期仍正确。所有三seed年度最高峰日期、事件偏差、幅度、漏报和误报见fold_metrics.csv、event_metrics.csv。

## 处理决定与边界

不替换原组合。上轮新污染物加回退保留为高值误差较低但误报较多的候选；本轮受限修正保留为失败消融。当前证据表明，仅在这两套预测之间调统一或正负系数，无法稳定地区分有效修正与噪声。后续若再推进，应检验能区分局地变化的额外过程信息，而不是再扩大系数或放宽本轮门槛。

所有数据封顶2021-02-21，保留7天空档，未读取后续内部验证或外层测试。训练期目标和日均口径仍有上游来源不确定性，不能据此认定困难峰为错误。历史年份已反复研究，属于开发性检验。三个种子不是三倍独立样本。

独立审计重建了输入、18个凸优化问题与9个无训练预热输出；逐点前向差异为0，时间边界、训练期约束、非负对偶KKT及梯度差分检查通过。两个独立评分器一致。数值计算通过不等于科学假设成立。

思路参考：[Cotter等，Training Well-Generalizing Classifiers for Fairness Metrics and Other Data-Dependent Constraints，ICML 2019](https://proceedings.mlr.press/v97/cotter19b.html)。该文研究约束在新数据上的泛化及独立约束数据；本轮是小型凸回归修正，未复现其双玩家分类算法，也不将已有约束优化思想称为本研究原创。

图中每个散点为同一日期三个seed预测均值；时序阴影为seed最小—最大范围，不是置信区间。指标表为逐seed指标均值，与先平均预测再计算的指标不同。
'''
(R/'本轮结论.md').write_text(text,encoding='utf-8')
au=json.loads((O/'audit_receipt.json').read_text());dec=json.loads((O/'screening_decision.json').read_text());assert au['verified']
(O/'本轮交付核验.json').write_text(json.dumps(dict(round_completed=True,audit_verified=au['verified'],progress_passed=dec['progress_passed'],problem_solved=dec['problem_solved'],adopted=False,guarded_fits=18,new_tree_fits=0,new_GAN_fits=0,target_changes=0,full_dates=1089,active_dates=724,warmup_dates=365),ensure_ascii=False,indent=2),encoding='utf-8')
print(R)
