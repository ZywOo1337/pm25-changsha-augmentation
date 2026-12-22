"""Summarize a completed optimization batch and all three seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import run_experiment as ex
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_results import markdown_table,paired_block_ci


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();out=args.output
    if not (out/"optimization_complete.json").exists():
        raise RuntimeError("Optimization batch is not complete.")
    frozen=json.loads((out/"frozen_choices.json").read_text(encoding="utf-8"))
    setting=frozen["mechanism_configuration"]
    test=pd.read_csv(out/"retrospective_test_metrics.csv")
    val=pd.read_csv(out/"replication_validation.csv")
    quality=pd.read_csv(out/"replication_synthetic_quality.csv")
    search=pd.read_csv(out/"validation_search.csv")
    keys=["task","kind","role"]
    measures=["rmse_all","rmse_pollution","mae","r2","pollution_recall","pollution_f1"]
    aggregate=test.groupby(keys)[measures].agg(["mean","std"]).reset_index()
    aggregate.columns=[c if isinstance(c,str) else "_".join([str(x) for x in c if x]) for c in aggregate.columns]
    aggregate.to_csv(out/"three_seed_test_summary.csv",index=False)
    val_aggregate=val.groupby(keys)[measures].agg(["mean","std"]).reset_index()
    val_aggregate.columns=[c if isinstance(c,str) else "_".join([str(x) for x in c if x]) for c in val_aggregate.columns]
    val_aggregate.to_csv(out/"three_seed_validation_summary.csv",index=False)
    pairs=[]
    for seed,task,kind in np.ndindex(3,2,3):
        sid=[42,2026,3407][seed];task_name=["same_day","next_day"][task];model_name=["rf","hgb","svr"][kind]
        folder=out/"replication"/f"seed_{sid}"
        full=pd.read_csv(folder/"selected_full"/f"predictions_{task_name}_{model_name}.csv",float_precision="round_trip")
        for reference in ["no_augmentation","unconstrained","bootstrap"]:
            ref=pd.read_csv(folder/reference/f"predictions_{task_name}_{model_name}.csv",float_precision="round_trip")
            pairs.append(dict(seed=sid,task=task_name,kind=model_name,reference=reference,
                **paired_block_ci(full.observed_pm25.to_numpy(),ref.predicted_pm25.to_numpy(),full.predicted_pm25.to_numpy(),repeats=2000)))
    pd.DataFrame(pairs).to_csv(out/"paired_retrospective_intervals.csv",index=False)
    figures=out/"figures";figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    roles=["no_augmentation","bootstrap","unconstrained","selected_full"]
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for i,task in enumerate(["same_day","next_day"]):
        row=aggregate[(aggregate.task==task)&(aggregate.kind==setting["kind"])].set_index("role").reindex(roles)
        for j,metric in enumerate(["rmse_all","rmse_pollution"]):
            axes[i,j].bar(roles,row[f"{metric}_mean"],yerr=row[f"{metric}_std"],capsize=4,
                color=["#17826f" if role=="selected_full" else "#546e9e" for role in roles])
            axes[i,j].set_title(f"{task}, {setting['kind']}: {'all dates' if j==0 else 'pollution dates'}")
            axes[i,j].set_ylabel("RMSE (ug/m3), mean +/- SD")
            axes[i,j].tick_params(axis="x",rotation=30,labelsize=8)
    fig.savefig(figures/"three_seed_retrospective_comparison.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    eligible=search[search.guard.astype(bool)]
    for ax,task in zip(axes,["same_day","next_day"]):
        g=eligible[eligible.task==task].groupby(["generator","ratio"]).score.min().reset_index()
        for name in g.generator.unique():
            data=g[g.generator==name].sort_values("ratio")
            ax.plot(data.ratio,data.score,marker="o",label=name)
        ax.axhline(1,color="black",ls="--",lw=.8)
        ax.set_title(f"Validation search: {task}")
        ax.set_xlabel("Augmentation ratio")
        ax.set_ylabel("Normalized validation score (lower is better)")
    axes[-1].legend(fontsize=7,ncol=2)
    fig.savefig(figures/"validation_search.png",dpi=180);plt.close(fig)
    q=quality.groupby("role")[["corr_pm_di","corr_pm_ri_proxy","peak_exceedance_rate","pm_std_ratio"]].mean().reset_index()
    choices=pd.DataFrame(frozen["deployment_choices"])
    baseline_grid=pd.read_csv(out/"round1_predictor_grid.csv")
    baseline_rows=[]
    for task,kind in [(t,k) for t in ["same_day","next_day"] for k in ["rf","hgb","svr"]]:
        rows=baseline_grid[(baseline_grid.task==task)&(baseline_grid.kind==kind)]
        initial=rows[rows['index']==0].iloc[0]
        best=rows[rows.guard.astype(bool)].sort_values(["score","index"]).iloc[0]
        baseline_rows.append(dict(task=task,kind=kind,original_rmse=initial.rmse_all,optimized_rmse=best.rmse_all,
            original_pollution_rmse=initial.rmse_pollution,optimized_pollution_rmse=best.rmse_pollution))
    table_columns=["kind","role","rmse_all_mean","rmse_all_std","rmse_pollution_mean","rmse_pollution_std","mae_mean","r2_mean"]
    blocks=[]
    for task in ["same_day","next_day"]:
        blocks.append(f"## 三种子验证复核 {task}\n\n"+markdown_table(val_aggregate[val_aggregate.task==task],table_columns))
        blocks.append(f"## 三种子回顾测试 {task}\n\n"+markdown_table(aggregate[aggregate.task==task],table_columns))
    primary=aggregate[(aggregate.task==setting["task"])&(aggregate.kind==setting["kind"])].set_index("role")
    before=primary.loc["no_augmentation","rmse_all_mean"];after=primary.loc["selected_full","rmse_all_mean"]
    before_poll=primary.loc["no_augmentation","rmse_pollution_mean"];after_poll=primary.loc["selected_full","rmse_pollution_mean"]
    report=["# 长沙 PM2.5 两轮优化与三种子复核结果","",
        f"两轮验证搜索和三个种子 42、2026、3407 已完成。共同机理配置在查看本批测试误差之前冻结：{setting['generator']}，配额 {setting['policy']}，扩充比例 {setting['ratio']}，合成样本权重 {setting['synthetic_weight']}。",
        f"以验证阶段选定的代表组合 {setting['task']} / {setting['kind']} 为例，三种子回顾测试整体 RMSE 从不扩充的 {before:.3f} 变为完整约束的 {after:.3f}，污染日 RMSE 从 {before_poll:.3f} 变为 {after_poll:.3f} μg/m³。这是固定验证选择后的结果，不以测试误差重新挑选代表模型。",
        "",
        "## 评价范围","",
        "本批搜索帧不含测试期数据；两个验证时间段都参与选参，不称独立确认集。原测试期已经在上一轮查看过，本报告中的测试结果为回顾复核，不能称新的盲测。全部种子及失败或不提升候选均保留。",
        "只把种子作为训练与采样随机性的复核，不挑选最佳种子。移动日期块区间仅描述在这些日期和已拟合模型条件下的不确定性，不证明外部地区或新时期的泛化。",
        "",
        "## 预测器调整与增强贡献分开判断","",
        markdown_table(pd.DataFrame(baseline_rows),["task","kind","original_rmse","optimized_rmse","original_pollution_rmse","optimized_pollution_rmse"]),
        "当天估计可加入年内日期正弦、余弦，利用已知时间戳。约束消融各组均用同一优化后的预测器，不能把预测器特征或参数的收益归因于物理化学损失。",
        "",
        "## 单独的验证选择","",
        markdown_table(choices,["task","kind","generator","policy","ratio","synthetic_weight","score","rmse_all","rmse_pollution"]),
        "这些是每种任务和预测器的独立验证选择。三种子机理比较使用前述共同配置，因此不能把上述每一行都称为已经单独三种子确认的配置。零扩充选择继续保留。",
        "",*blocks,"",
        "## 生成样本的机理质量","",
        markdown_table(q,["role","corr_pm_di","corr_pm_ri_proxy","peak_exceedance_rate","pm_std_ratio"]),
        "DI 与 RI_proxy 从生成基础变量可微计算，三项软约束保持。温和配额与每类上限是对原反比例规则的扩展；合成样本权重降低其对预测器的影响。第二轮峰值项按训练标准差定标，原 Min-Max 定标版本仍保留为对照。",
        "软协方差约束不保证单个样本的因果机制；筛选和重新加权后相关性可能改变，不能仅凭训练损失变小断言整体增强集满足全部统计方向。",
        "RI_proxy 使用 NO2+MDA8。它是臭氧日最大 8 小时平均的代理，与日均 O3 不完全等价。用户指定最终数据此前已插补，上游拟合范围不能从本文件独立核验。",
        "",
        "## 配对日期块区间","",
        markdown_table(pd.DataFrame(pairs)[(pd.DataFrame(pairs).task==setting['task'])&(pd.DataFrame(pairs).kind==setting['kind'])],
            ["seed","reference","delta_rmse_all","all_ci_low","all_ci_high","delta_rmse_pollution","pollution_ci_low","pollution_ci_high"]),
        "差值为完整约束组减参考组，负数表示误差降低。连续 7 日循环移动块重采样 2000 次，区间跨 0 时不支持该比较具有稳定的日期抽样优势。",
        "",
        "![验证搜索](figures/validation_search.png)",
        "![三种子回顾比较](figures/three_seed_retrospective_comparison.png)"]
    (out/"循环优化结果报告.md").write_text("\n\n".join(report),encoding="utf-8")
    print(f"Report saved: {out/'循环优化结果报告.md'}",flush=True)


if __name__=="__main__":main()
