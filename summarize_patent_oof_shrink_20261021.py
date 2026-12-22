"""Account for concentration gains and event costs without selecting new parameters."""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/patent_oof_residual_shrink_20261021"
LABELS={"Nmean":"邻城同日均值", "R22_raw":"未扩充·原解码", "G_phys_raw":"物化GAN·原解码",
    "G_no_cov_raw":"关闭DI/RI损失GAN·原解码", "D_phys_raw":"真实重复·原解码",
    "R22_oof":"未扩充·训练内校准", "G_phys_oof":"物化GAN·训练内校准",
    "G_no_cov_oof":"关闭DI/RI损失GAN·训练内校准", "D_phys_oof":"真实重复·训练内校准"}


def read(path):
    return pd.read_csv(path,float_precision="round_trip",dtype={"fold":str})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def table(df):
    def fmt(x):
        if pd.isna(x): return "—"
        if isinstance(x,(float,np.floating)): return f"{x:.3f}"
        return str(x)
    return "\n".join(["| "+" | ".join(df.columns)+" |", "| "+" | ".join(["---"]*len(df.columns))+" |"]+
        ["| "+" | ".join(fmt(x) for x in row)+" |" for row in df.itertuples(index=False,name=None)])


def main():
    report=OUT/"report"
    report.mkdir(exist_ok=True)
    if (report/"本轮结论.md").exists(): raise FileExistsError("Do not overwrite a completed conclusion")
    paths=[OUT/x for x in ["predictions_full_calendar.csv","pooled_metrics.csv","mean_seed_metrics.csv",
        "fold_metrics.csv","event_metrics.csv","alphas.json","adoption_decision.json","completion.json"]]
    hashes={str(p):sha(p) for p in paths}
    p, pool, means, folds, events=[read(x) for x in paths[:5]]
    assert p.date.max()<= "2021-02-21"
    alpha=json.loads(paths[5].read_text(encoding="utf-8"))
    decision=json.loads(paths[6].read_text(encoding="utf-8"))
    keys=["fold","seed","segment","observed_start","observed_end","observed_peak_date"]
    old=events[events.arm=="G_phys_raw"].drop(columns="arm")
    new=events[events.arm=="G_phys_oof"].drop(columns="arm")
    merged=old.merge(new,on=keys,suffixes=("_raw","_oof"),validate="one_to_one")
    assert len(merged)==144
    assert np.array_equal(merged.observed_peak_raw,merged.observed_peak_oof)
    both=merged.matched_raw & merged.matched_oof
    changed=(merged.matched_raw!=merged.matched_oof)|(both&(merged.peak_offset_days_raw!=merged.peak_offset_days_oof))
    changes=merged[changed].copy()
    lost=merged[merged.matched_raw & ~merged.matched_oof].copy()
    gained=merged[~merged.matched_raw & merged.matched_oof].copy()
    for ix, row in lost.iterrows():
        a=p[(p.fold==row.fold)&(p.seed==row.seed)&p.evaluable]
        lo=str((pd.Timestamp(row.observed_start)-pd.Timedelta(days=1)).date())
        hi=str((pd.Timestamp(row.observed_end)+pd.Timedelta(days=1)).date())
        for arm,label in [("Nmean","neighbour"),("G_phys_raw","raw"),("G_phys_oof","oof")]:
            values=a[(a.arm==arm)&a.date.between(lo,hi)]
            lost.loc[ix,label+"_max_in_event_plus1day"]=values.predicted_pm25.max()
    changes.to_csv(report/"峰时或匹配变化_全部seed.csv",index=False,encoding="utf-8-sig")
    lost.to_csv(report/"新增漏报_全部seed.csv",index=False,encoding="utf-8-sig")
    gained.to_csv(report/"新增检出_全部seed.csv",index=False,encoding="utf-8-sig")
    common=[]
    for seed,g in merged.groupby("seed"):
        shared=g[g.matched_raw & g.matched_oof]
        common.append(dict(seed=int(seed), common_matched=len(shared),
            raw_mae=float(shared.peak_offset_days_raw.abs().mean()),
            oof_mae=float(shared.peak_offset_days_oof.abs().mean()),
            newly_missed=int((g.matched_raw & ~g.matched_oof).sum()),
            newly_detected=int((~g.matched_raw & g.matched_oof).sum()),
            timing_changes_among_common=int((shared.peak_offset_days_raw!=shared.peak_offset_days_oof).sum())))
    common=pd.DataFrame(common)
    common.to_csv(report/"相同已匹配过程_峰时对照.csv",index=False,encoding="utf-8-sig")
    k=["rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events","matched_peak_time_mae"]
    view=means.set_index("arm").loc[list(LABELS),k].reset_index()
    view.arm=view.arm.map(LABELS)
    view.columns=["方案","整体RMSE","高值RMSE","普通日RMSE","分段漏报","分段误报","匹配峰时MAE"]
    view.to_csv(report/"主要指标_三seed均值.csv",index=False,encoding="utf-8-sig")
    fm=folds.drop(columns="seed").groupby(["fold","arm"])[["rmse_all","rmse_high","rmse_clean"]].mean().reset_index()
    fm=fm[fm.arm.isin(["Nmean","R22_oof","G_phys_raw","G_phys_oof"])]
    fm.to_csv(report/"分历史折误差.csv",index=False,encoding="utf-8-sig")
    per=pool[pool.arm=="G_phys_oof"][["seed"]+k]
    per.to_csv(report/"新物化GAN_全部seed.csv",index=False,encoding="utf-8-sig")
    am=pd.DataFrame([dict(fold=fold,alpha=a["alpha"],raw_alpha=a["raw_alpha"],n_oof=a["n_oof"],
        n_oof_high=a["n_oof_high"],oof_first=a["oof_first"],oof_last=a["oof_last"]) for fold,a in alpha.items()])
    am.to_csv(report/"训练内校准系数.csv",index=False,encoding="utf-8-sig")
    mm=means.set_index("arm")
    pct=lambda col,ref:100*(mm.loc["G_phys_oof",col]/mm.loc[ref,col]-1)
    losscols=keys+["observed_peak_raw","prediction_at_observed_peak_raw","prediction_at_observed_peak_oof",
        "raw_max_in_event_plus1day","oof_max_in_event_plus1day"]
    newdate=sorted(lost.observed_peak_date.unique().tolist())
    comparison=[]
    for baseline in ["Nmean","R22_oof","G_phys_raw","G_no_cov_oof","D_phys_oof"]:
        comparison.append(dict(baseline=baseline,overall_change_pct=pct("rmse_all",baseline),
            high_change_pct=pct("rmse_high",baseline),ordinary_change_pct=pct("rmse_clean",baseline)))
    compared=pd.DataFrame(comparison)
    compared.to_csv(report/"收益归因_相同比较口径.csv",index=False,encoding="utf-8-sig")
    text=f"""# 训练内残差校准实验：本轮结论

本轮新增9个真实样本HGB，用于三个历史训练折内部的时间留出；新增GAN为0。已有GAN、物化损失、AP、配额、合成库和外层模型全部复用。数值访问截至2021-02-21，没有访问外层测试。

## 结果

相对上一轮物化GAN，整体RMSE变化{pct('rmse_all','G_phys_raw'):.2f}%，普通日{pct('rmse_clean','G_phys_raw'):.2f}%，高值{pct('rmse_high','G_phys_raw'):.2f}%。降低局地修正强度改善了平均误差，但高值整体基本持平，漏报与峰时退步。当前不替换主模型。

{table(view)}

RMSE单位μg/m³；峰时MAE单位天。先逐seed合并历史日评分，再对三个seed取均值，包含生成资格失败回退。1020个共同可评价日，其中117个高值日；1089日完整日历保留69个不可评价日。事件指标在缺档处分段，只描述48个可观察片段，并含4个边界删失片段。不是全时段完整过程的无偏估计。

相比零训练邻城均值，新候选整体误差变化{pct('rmse_all','Nmean'):.2f}%，高值{pct('rmse_high','Nmean'):.2f}%，普通日{pct('rmse_clean','Nmean'):.2f}%。三个seed分别通过预先规定的浓度误差检查，但未通过相对原R22的峰时和漏报检查；物化库资格仍5/9。

## 方法与系数来源

每个外层训练期，以最后可用真实训练标签为末日取365个日历日，固定拆成三个连续块。每块只用更早真实行训练R22；来源截止为块首日前8天23时，检查Date+1天的实际日窗口终点。缺档不压缩。没有将全外层GAN或AP模型带入内层。

由训练内留出预测q与真实局地残差r计算alpha=clip(sum(r*q)/sum(q*q),0,1)。所有系数保存并固定后，才开始历史评价。每折系数给所有方案与三个seed共用，不按评价日期或高值真实标签切换。最终估计max(0,邻城均值+alpha*原始HGB残差)。本次内层与外层均需检查负预测投影次数，详见alpha和复用记录。

{table(am)}

alpha闭式解针对未截零的残差平方损失；训练内拟合alpha后的误差不是独立验证成绩。收缩、残差建模及条件GAN均为既有方法，不宣称新增算法创新。

## 新增漏报与峰时变化

原物化GAN与新候选按完全相同观测过程键配对，三个seed合计新增漏报{len(lost)}次、恢复检出{len(gained)}次；这是seed×过程计数，独立日期为{len(newdate)}个：{', '.join(newdate)}。完整日期、参考峰值、收缩前后窗口最大值保存在新增漏报CSV，不能删除这些过程后重算成绩。

{table(lost[losscols])}

新增漏报有两种不同原因。2019-10-22和2020-03-23在三个seed中均由原先略高于75变为低于75，共6次。另1次为seed3407的2019-12-27：当天预测其实由91.72升至97.69，仍高于75；但12月28日预测谷值由74.58升至75.72，连接了27日与30日开始的两个观测过程。一个预测过程在一一匹配中只能对应一个观测过程，因此27日被计为未匹配。不能将这一次解释为当天浓度低估；原定指标完整保留。

为避免匹配集合变化掩盖峰时，另在两方案都匹配成功的共同过程中计算：

{table(common)}

原先2018-12-01、2019-09-21、2021-01-05，以及2020-12-28、2021-01-28两个双峰案例全部作图。第一、第三原峰过去已经对齐，不计为新解决；2019-09-21仍无完整档案参考，原表196.04来源未明，保留缺口，不称解决。

## 收益归因与局限

{table(compared)}

相同校准下物化GAN与未扩充、关闭DI/RI软损失、真实重复对照分别比较。解码本身的改善不能归给GAN。开启/关闭软损失还包含生成库是否通过资格的差异，不等于纯梯度效应。每折每seed完整指标、最高峰日期和事件峰日偏差保存在输出CSV。

本轮发现统一降低修正幅度存在事件识别代价，不能据此声称原峰时问题解决。若继续研究，应先解释新增漏报和共同过程的排序变化，再提出训练期可检验的改动；不能用历史评价峰顶来挑系数或手动抬升曲线。

数据为统一日窗口档案研究参考，非官方认证日值；原表气象窗口及上游CTGAN拟合范围未完全核实。RI仍是NO2日均+MDA8的混合平均算子代理，DI/RI软方向不直接保证峰时。AP三个折B未触发原0.60门槛，因此扩充属于专利骨架的强制机制消融。历史年份反复用于开发，任何改进都不是独立泛化确认。

## 文件与核验

训练方案：protocol_before_training.json；系数冻结：coefficients_frozen_before_evaluation.json；独立核验：independent_verification.json；最终采用判断：adoption_decision.json。判定adopt={str(decision['adopt']).lower()}，原主模型保留。

全套图位于本目录，固定峰图显示新GAN全部seed。报告中的seed均值指标与图中三seed平均预测是不同统计量，图例分别标注。
"""
    (report/"本轮结论.md").write_text(text,encoding="utf-8")
    assert all(sha(p)==h for p,h in hashes.items())
    summary=dict(new_fits=0, matched_observed_pairs=len(merged), new_missed_seed_events=len(lost),
        restored_seed_events=len(gained), distinct_new_missed_dates=newdate,
        source_sha256=hashes, event_comparison_is_posthoc=True, no_new_parameter_selection=True)
    (report/"诊断来源核验.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(lost[losscols].to_string(index=False))
    print(common.to_string(index=False))
    print(compared.to_string(index=False))


if __name__=="__main__":
    main()
