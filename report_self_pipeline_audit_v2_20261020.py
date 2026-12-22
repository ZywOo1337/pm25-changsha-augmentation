"""Deliver the self-audit and a corrected chart without modifying old results."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/self_pipeline_audit_v2_20261020'
FORENSIC=ROOT/'outputs/peak_source_forensics_20261020'
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    receipt=js(OUT/'audit_receipt.json');assert receipt['completed']
    report=OUT/'report';report.mkdir(exist_ok=True)
    pred=csv(OUT/'replayed_predictions_NO_LABELS.csv');ref=csv(OUT/'independent_reference.csv')
    g=pred.merge(ref,on=['date','fold'],validate='many_to_one')
    low=g[['local_expert','shared_expert','neighbour_base']].min(axis=1)
    high=g[['local_expert','shared_expert','neighbour_base']].max(axis=1)
    assert np.all((g.predicted_pm25>=low-1e-10)&(g.predicted_pm25<=high+1e-10))
    # This uses reference y ONLY to calculate a retrospective lower bound on
    # error attainable within the convex envelope. Never an inference output.
    distance=np.maximum(np.maximum(low-g.reference_pm25,g.reference_pm25-high),0)
    g['envelope_lower']=low;g['envelope_upper']=high;g['unavoidable_abs_error_within_envelope']=distance
    g['actual_squared_error']=(g.predicted_pm25-g.reference_pm25)**2
    g['envelope_squared_error_lower_bound']=distance**2
    g['prediction_label']='frozen_C';g['bound_label']='retrospective_oracle_bound_NOT_a_prediction'
    assert (g.envelope_squared_error_lower_bound<=g.actual_squared_error+1e-8).all()
    g.to_csv(OUT/'capacity_bounds_NOT_MODEL_PREDICTIONS.csv',index=False)
    rows=[]
    for seed,t in g.groupby('seed'):
        for name,mask in [('all',np.ones(len(t),bool)),('high',t.reference_pm25>75),('ordinary',t.reference_pm25<=75)]:
            q=t[mask];rows.append(dict(seed=int(seed),subset=name,n=len(q),
                reference_above_all_experts=int((q.reference_pm25>q.envelope_upper).sum()),
                reference_below_all_experts=int((q.reference_pm25<q.envelope_lower).sum()),
                actual_RMSE=float(np.sqrt(q.actual_squared_error.mean())),
                oracle_envelope_error_floor=float(np.sqrt(q.envelope_squared_error_lower_bound.mean())),
                SSE_floor_fraction=float(q.envelope_squared_error_lower_bound.sum()/q.actual_squared_error.sum())))
    bounds=pd.DataFrame(rows);bounds.to_csv(OUT/'capacity_bounds_each_seed.csv',index=False)
    avg=bounds.groupby('subset').mean(numeric_only=True).drop(columns='seed').reset_index()
    avg.to_csv(OUT/'capacity_bounds_seed_means.csv',index=False)
    # A publication chart's statistic is computed from the exact points drawn.
    data=csv(FORENSIC/'all_reconstructions.csv')
    data=data[data.evaluated & data.window.eq(0)]
    cohort=data.groupby('date').agg(reference=('archive_reference','first'),prediction=('prediction','mean'),naive=('naive5h','first')).reset_index()
    assert len(cohort)==878;cohort.to_csv(report/'修正版图_全部绘图数据.csv',index=False,encoding='utf-8-sig')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['SimSun','DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,
        'axes.linewidth':.8,'xtick.direction':'in','ytick.direction':'in','pdf.fonttype':42,'savefig.dpi':300})
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.65),sharex=True,sharey=True);chartmetrics=[]
    for ax,col,title in zip(axes,['naive','prediction'],['(a) 直接取 5 小时均值','(b) 三 seed 重建均值']):
        rmse=float(np.sqrt(np.mean((cohort[col]-cohort.reference)**2)));chartmetrics.append(dict(series=col,RMSE=rmse,n=len(cohort)))
        ax.scatter(cohort.reference,cohort[col],s=10,color='#2875ad',alpha=.35,edgecolors='none')
        ax.plot([0,300],[0,300],color='black',ls='--',lw=.9);ax.set_aspect('equal')
        ax.set_xlim(0,300);ax.set_ylim(0,300);ax.set_xticks([0,100,200,300]);ax.set_yticks([0,100,200,300])
        ax.set_title(title,loc='left',fontsize=10);ax.text(.05,.94,f'n = {len(cohort)}\nRMSE = {rmse:.2f}',va='top',transform=ax.transAxes)
        ax.set_xlabel(r'档案日均 / ($\mathrm{\mu g\,m^{-3}}$)');ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel(r'重建日均 / ($\mathrm{\mu g\,m^{-3}}$)')
    fig.subplots_adjust(left=.11,right=.98,top=.89,bottom=.18,wspace=.18)
    for ext in ['png','pdf','svg']:fig.savefig(report/f'修正版_绘图值与指标一致.{ext}',bbox_inches='tight')
    plt.close(fig);dump(report/'plot_metrics.json',chartmetrics)
    peaks=csv(OUT/'isolated_peak_expert_envelope.csv')
    metrics=csv(OUT/'evaluation/mean_seed_metrics.csv')
    bugs=js(OUT/'reproductions/reproduced_failures.json');attrib=js(OUT/'active_method_attribution.json')
    content=f'''# 本轮自身流程排查与修复

本轮先查代码、输入边界、模型能力和结果表达，不把预测失败直接归咎于原表。完成 39 项测试、24 组训练数据核对、18 个树模型原生/JSON 双路预测、9 个融合模型重放。没有新训练，没有修改目标值或旧结果。

## 已复现并修复的代码缺口

| 问题 | 旧实现的可复现行为 | 新入口的处理 | 当前历史成绩是否受影响 |
|---|---|---|---|
| 整组结果缺失 | 模型 B 缺一个完整年份，模型 A 提供该年后仍显示完成 | 要求与固定 seed × 模型 × 年份清单完全一致，逐组逐日核对 | 否，当前 9 组完整 |
| 历史窗口遇到缺日 | 三城同时删去 1 月 10 日后，1 月 11 日 lag1 实际取了 1 月 9 日 | 特征构造前要求三城同日期且日历连续；不隐式填补 | 否，当前前缀连续 |
| seed 编号被截断 | seed=42.5 会被导出为整数 42 | 拒绝非整数 seed | 否，当前三个 seed 均为合法整数 |
| 无事件结果文件不可读 | 无高值事件时生成没有列头的空 CSV | 即使零行也保留事件列头 | 否，当前各折均有事件 |

这几项是代码真实存在的边界缺口，不能当作已经找到 2019 年尖峰失败的直接原因。旧文件保留，未来入口改用 `pm25_pipeline_v2.py` 和 `evaluate_pm25_predictions_v2.py`。

## 已落实的输入与推理检查

- 特征入口明确指定 `legacy_replay`、`reject_invalid` 或 `project_inputs`；负 PM₂.₅、负 MDA8 和越界 RH 的处理不再由不同分支各自决定。修复输入时原始目标单独保存。
- 预处理改变后，禁止直接套用当前冻结 C checkpoint；需要另起实验重新训练。本轮仅重放原预处理，没有把修复后输入偷偷送入旧模型。
- 单城市推理接口只取当天及之前七天。目标城市当天 PM₂.₅ 可以缺失，不暴露其他“掩蔽目标城市”的临时行，也不从未来环境取值。
- 分别在三个峰日、三个城市测试：隐藏目标城市当天 PM₂.₅、将之后所有数值改为 999999，当天输入均保持不变。
- 日期标签须显式为 YYYY-MM-DD。时区和小时聚合必须在进入日数据模型之前解决，不能让程序暗中换算或截断。
- 新入口未替最终表推断真实日均窗口；窗口仍标为 unknown。

完整数据特征与历史张量最大差 **{receipt['maximum_feature_difference']:.1f}**，float32 输入逐项一致。两个推理路径的逐树结果一致；全部 3267 条 C 预测与原导出最大差 **{receipt['max_prediction_difference']:.3g}**。24 组训练数组、训练截止日、折外融合行与统计量核对通过。上游 CTGAN 的拟合范围仍缺证据，因此这些检查不能证明上游没有泄漏。

## 我们自己的结构限制

当前 C 是邻城基线、本地专家、共享专家的非负加权平均，权重总和为 1。它无法超出这三个分量的最小值与最大值。

{peaks[['seed','local_expert','shared_expert','neighbour_base','predicted_pm25','reference_pm25']].round(3).to_markdown(index=False)}

在 2019-09-21，三个分量最高只有 **70.824**，当前组合无论怎样调整合法权重都到不了 **196.042**。因此，现有结构和现有分量确实有能力上限；不能把这个失败全部解释为数据问题。

对全部日期进一步计算“如果事后知道参考值，在三个分量范围内能达到的最小误差”：

{avg.round(4).to_markdown(index=False)}

`oracle_envelope_error_floor` 是回看参考值后得到的数学下界，绝不是新模型成绩。它仅回答现有三个分量构成的范围有多大限制；不能用于推理、不能作为优化后的预测曲线。`SSE_floor_fraction` 是这一误差下界占当前平方误差的比例，不是因果归因比例。普通凸组合权重优化无法消除这个下界；但增加新分量或改变模型结构可能改变下界。此前取消范围限制的加性候选没有整体稳定获益，不能简单重复放开约束后宣称修好。

## 方法执行与表述纠正

当前保留的是 C_oof_simplex，使用 RI、扩散条件等代理特征；它的训练样本中没有本项目新增 GAN 合成行，融合层没有 P 候选的显式物化软约束损失。用户提供的原始表已经经过 CTGAN 处理，这是上游数据属性，与本项目 GAN 扩充不同。

此前“保留物化约束和 GAN”只适用于历史候选和记录。当前主结果不能称为“完整专利方法已实现并验证”。本轮新增 `active_method_attribution.json`，把当前实际启用的组件明确登记。NO₂+MDA8 仍是代理，不等同于严格化学守恒。

## 图表口径修正

上一轮图画的是三个 seed 的预测均值，但标注为三个 seed 各自 RMSE 的均值 6.39。原图说明写明了差异，不过主图标注仍容易误读。

修正版从实际绘图向量直接计算：三 seed 均值预测 RMSE = **6.28**。各 seed RMSE 的均值仍为 **6.39**，这个统计量没有变；6.39 到 6.28 不是新训练带来的提升。两者都属于缺测重建诊断，不能代替当前主模型的浓度估计成绩。

![修正图](修正版_绘图值与指标一致.png)

## 重算后的主结果

{metrics.round(6).to_markdown(index=False)}

当前主模型整体 RMSE 仍为 **8.31**，高值日 **18.34**，普通日 **5.95 μg/m³**。新评估入口完整核对了三 seed × 三年，并从独立原表前缀按日期匹配参考值；没有删日期，没有筛选有利 seed，事件仍分折计算后汇总。

本轮修复的是计算流程和报告口径，并确认现有融合结构在孤立尖峰上的能力限制；尚未修好 196.04 对应的预测。所有读取数值截止 2021-02-21，后续内部验证和外层测试未打开。历史评估年份已被反复用于开发，不能称为盲测。

后续实验须同时满足：使用新数据入口与固定评估清单；单独报告是否启用 GAN 和物化损失；原始目标、档案重建标签与来源状态分别保存。若检验新的局地突增分量，须通过过去折外样本学习，并对照当前 C 的整体、高值、普通日和过程指标；不再只调整现有凸组合权重来追逐这一个点。
'''
    (report/'自身问题排查与修复.md').write_text(content,encoding='utf-8')
    dump(OUT/'test_execution_receipt.json',dict(command='D:/anaconda/python.exe -m unittest -v test_pm25_pipeline_v2 test_pm25_evaluation',
        tests_run=39,passed=True,source='actual command exit0 and unittest OK from session70349',test_seconds=1.180))
    protected=js(OUT/'protected_source_hashes.json')
    for p,h in protected.items():assert sha(p)==h,p
    manifest={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'pm25_pipeline_v2.py',ROOT/'evaluate_pm25_predictions_v2.py',
        ROOT/'test_pm25_pipeline_v2.py',ROOT/'run_self_pipeline_audit_v2_20261020.py',Path(__file__)]}
    dump(OUT/'new_code_hashes.json',manifest)
    dump(report/'交付核验.json',dict(completed=True,original_scores_unchanged=True,original_data_unchanged=True,
        new_fits=0,tests_passed=39,bug_reproductions=4,chart_statistic_corrected=True,peak_prediction_fixed=False,
        numeric_cap='2021-02-21',new_evaluation_entry='evaluate_pm25_predictions_v2.py',
        feature_entry='pm25_pipeline_v2.py',historical_sources_unchanged=len(protected)))
    print(avg.to_string(index=False));print(metrics.to_string(index=False));print(str(report.resolve()))

if __name__=='__main__':main()
