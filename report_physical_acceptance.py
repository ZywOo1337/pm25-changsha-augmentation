"""Final report for round 3, preserving all seeds and rejected profiles."""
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


def aggregate(frame):
    result=frame.groupby(["task","kind","role"])[["rmse_all","rmse_pollution","mae","r2","pollution_recall"]].agg(["mean","std"]).reset_index()
    result.columns=["_".join(str(x) for x in c if x) if isinstance(c,tuple) else c for c in result.columns]
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();out=args.output
    if not (out/"round3_complete.json").exists():raise RuntimeError("Round 3 incomplete.")
    frozen=json.loads((out/"frozen_round3_choices.json").read_text(encoding="utf-8"))
    choices=pd.DataFrame(frozen["choices"])
    test=pd.read_csv(out/"retrospective_test_metrics.csv")
    val=pd.read_csv(out/"selected_validation_metrics.csv")
    quality=pd.read_csv(out/"selected_physical_quality.csv")
    accepted=quality[quality.role=="selected_full"]
    if not accepted.passed.all():raise AssertionError("A promoted generated dataset failed physics acceptance.")
    if sorted(test.seed.unique().tolist())!=[42,2026,3407]:raise AssertionError("Missing seed.")
    if len(test)!=72:raise AssertionError("Missing comparison output.")
    summary=aggregate(test);vsummary=aggregate(val)
    summary.to_csv(out/"three_seed_test_summary.csv",index=False)
    vsummary.to_csv(out/"three_seed_validation_summary.csv",index=False)
    paired=[]
    for seed,task,kind in [(s,t,k) for s in [42,2026,3407] for t in ["same_day","next_day"] for k in ["rf","hgb","svr"]]:
        folder=out/"replication"/f"seed_{seed}"
        full=pd.read_csv(folder/"selected_full"/f"predictions_{task}_{kind}.csv",float_precision="round_trip")
        for reference in ["no_augmentation","unconstrained","bootstrap"]:
            ref=pd.read_csv(folder/reference/f"predictions_{task}_{kind}.csv",float_precision="round_trip")
            paired.append(dict(seed=seed,task=task,kind=kind,reference=reference,
                **paired_block_ci(full.observed_pm25.to_numpy(),ref.predicted_pm25.to_numpy(),full.predicted_pm25.to_numpy(),repeats=2000)))
    pd.DataFrame(paired).to_csv(out/"paired_retrospective_intervals.csv",index=False)
    improvements=[]
    for task,kind in [(t,k) for t in ["same_day","next_day"] for k in ["rf","hgb","svr"]]:
        f=summary[(summary.task==task)&(summary.kind==kind)].set_index("role")
        base,full=f.loc["no_augmentation"],f.loc["selected_full"]
        improvements.append(dict(task=task,kind=kind,baseline_rmse=base.rmse_all_mean,accepted_full_rmse=full.rmse_all_mean,
            rmse_change_percent=100*(full.rmse_all_mean/base.rmse_all_mean-1),
            baseline_pollution_rmse=base.rmse_pollution_mean,accepted_full_pollution_rmse=full.rmse_pollution_mean,
            pollution_change_percent=100*(full.rmse_pollution_mean/base.rmse_pollution_mean-1)))
    change=pd.DataFrame(improvements);change.to_csv(out/"change_against_optimized_baseline.csv",index=False)
    figures=out/"figures";figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for i,task in enumerate(["same_day","next_day"]):
        for j,metric in enumerate(["rmse_all","rmse_pollution"]):
            f=summary[(summary.task==task)&summary.role.isin(["no_augmentation","selected_full"])].set_index(["kind","role"])
            x=np.arange(3)
            for shift,role,color,label in [(-.18,"no_augmentation","#546e9e","Optimized real-data baseline"),(.18,"selected_full","#17826f","Accepted full constraints")]:
                rows=f.xs(role,level="role").reindex(["rf","hgb","svr"])
                axes[i,j].bar(x+shift,rows[f"{metric}_mean"],width=.36,yerr=rows[f"{metric}_std"],capsize=4,color=color,label=label)
            axes[i,j].set_xticks(x,["RF","HGB","SVR"])
            axes[i,j].set_title(f"{task}: {'all dates' if j==0 else 'pollution dates'}")
            axes[i,j].set_ylabel("RMSE (ug/m3), mean +/- SD")
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=2,fontsize=9)
    fig.savefig(figures/"accepted_three_seed_comparison.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,col,title in zip(axes,["corr_pm_di","corr_pm_ri_proxy"],["Actual augmentation: PM2.5 vs DI","Actual augmentation: PM2.5 vs RI proxy"]):
        for seed in [42,2026,3407]:
            f=accepted[accepted.seed==seed].sort_values(["task","kind"])
            labels=f.task.str.replace("_day","")+"/"+f.kind.str.upper()
            ax.plot(labels,f[col],marker="o",label=f"Seed {seed}")
        ax.axhline(0,color="black",ls="--",lw=.8);ax.set_title(title);ax.tick_params(axis="x",rotation=30,labelsize=8)
    axes[-1].legend(fontsize=8)
    fig.savefig(figures/"actual_augmentation_physics.png",dpi=180);plt.close(fig)
    columns=["kind","role","rmse_all_mean","rmse_all_std","rmse_pollution_mean","rmse_pollution_std","mae_mean","r2_mean"]
    blocks=[]
    for task in ["same_day","next_day"]:
        blocks.append(f"## 三种子验证结果 {task}\n\n"+markdown_table(vsummary[vsummary.task==task],columns))
        blocks.append(f"## 三种子回顾测试 {task}\n\n"+markdown_table(summary[summary.task==task],columns))
    physics_profiles=pd.read_csv(out/"actual_augmentation_physics.csv")
    failed=physics_profiles[~physics_profiles.passed].groupby(["ratio","policy"]).size().reset_index(name="failed_seeds")
    report=["# 长沙 PM2.5 三轮优化与机理验收结果","",
        "已完成前两轮参数搜索、三种子训练和第三轮实际扩充集验收。原反比例重加权会使部分种子的 RI_proxy 关系反转，第三轮仅从三个种子都通过机理验收的方案中选优。15项核心检查通过。",
        "当前入选的非零扩充集全部满足约定的 DI 负向、RI_proxy 正向、历史峰值和派生量定义检查。这是生成数据的符号与数值验收，不等于物理化学因果机制已被独立验证。",
        "",
        "## 最终验证选择","",
        markdown_table(choices,["task","kind","ratio","policy","synthetic_weight","mean_score"]),
        "预测器参数沿用第一轮验证选择。各任务与模型采用自己的入选配额，三种子均使用同一配置，不挑最佳种子。ratio=0 的组不生成新样本，对照结果也等于真实数据基线。",
        "",
        "## 与优化后真实数据基线比较","",
        markdown_table(change,["task","kind","baseline_rmse","accepted_full_rmse","rmse_change_percent","baseline_pollution_rmse","accepted_full_pollution_rmse","pollution_change_percent"]),
        "变化百分比小于0表示误差降低。当天估计与次日预测分开，整体与污染日误差分开；不能把单项改善称为全面提升。",
        "",*blocks,"",
        "## 实际使用的扩充集逐种子机理检查","",
        markdown_table(accepted,["seed","task","kind","ratio","policy","passed","corr_pm_di","corr_pm_ri_proxy","peak_exceedance_rate","identity_DI_max_abs_error","identity_RI_max_abs_error"],decimals=6),
        "未通过的无约束或重复采样对照保留原样，完整数据见 selected_physical_quality.csv。对照的机理方向不被强行改正。",
        "",
        "## 拒绝的原反比例方案","",
        markdown_table(failed,["ratio","policy","failed_seeds"]),
        "拒绝仅依据训练条件生成的实际扩充集；随后再用验证表现选择。没有把测试标签或误差用于筛选这些配置。",
        "",
        "## 结果边界","",
        "本批测试日期已在前轮查看过，属于回顾评价，不是新的盲测。三种子搜索平均验证误差也参与选参，因此验证结果不代表完全独立的确认实验。所有失败和退化均保存。",
        f"完整约束采用同一 {frozen['generator']} 生成器，不因第三轮重新筛选而改变生成器权重。新增验收是对交底书的实施扩展；温和配额使用 Ni^−0.5，带上限的配额限制每类生成量不超过3Ni。",
        "训练期 B 约0.793，严格交底书的 B<0.6 触发条件未满足；本报告属于明确标记的主动扩充研究分支，不能改称严格触发规则自然执行的结果。",
        "RI_proxy=NO2+MDA8，使用日最大8小时臭氧代理；弱正相关不自动构成化学机制证据。DI 使用 BLH×10米风分量合成风速。新数据或独立时段的验证仍需另外开展。",
        "",f"![三种子误差比较]({(figures/'accepted_three_seed_comparison.png').as_posix()})",
        f"![实际扩充集的机理方向]({(figures/'actual_augmentation_physics.png').as_posix()})"]
    (out/"最终循环优化报告.md").write_text("\n\n".join(report),encoding="utf-8")
    print(f"Report saved: {out/'最终循环优化报告.md'}",flush=True)


if __name__=="__main__":main()
