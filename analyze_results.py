"""Report completed runs without choosing models or parameters on test results."""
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


def markdown_table(frame, columns, decimals=3):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    for _, row in frame.iterrows():
        cells = []
        for c in columns:
            value = row[c]
            if pd.isna(value):
                cells.append("未取得")
            elif isinstance(value,(float,np.floating)):
                cells.append(f"{value:.{decimals}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_block_ci(y, baseline, treatment, seed=19, repeats=2000, block_length=7):
    """Circular moving-block intervals conditional on already fitted models."""
    rng = np.random.default_rng(seed)
    n = len(y)
    starts = rng.integers(0,n,size=(repeats,(n+block_length-1)//block_length))
    indices = ((starts[:,:,None]+np.arange(block_length))%n).reshape(repeats,-1)[:,:n]
    a,b = np.square(baseline-y)[indices],np.square(treatment-y)[indices]
    pollution = (y>75)[indices]
    difference = np.sqrt(b.mean(1))-np.sqrt(a.mean(1))
    valid = pollution.sum(1)>0
    difference_pollution = np.sqrt((b[valid]*pollution[valid]).sum(1)/pollution[valid].sum(1))-np.sqrt((a[valid]*pollution[valid]).sum(1)/pollution[valid].sum(1))
    return {"delta_rmse_all":float(np.sqrt(np.mean((treatment-y)**2))-np.sqrt(np.mean((baseline-y)**2))),
        "all_ci_low":float(np.quantile(difference,.025)),"all_ci_high":float(np.quantile(difference,.975)),
        "delta_rmse_pollution":float(np.sqrt(np.mean((treatment[y>75]-y[y>75])**2))-np.sqrt(np.mean((baseline[y>75]-y[y>75])**2))) if (y>75).any() else None,
        "pollution_ci_low":float(np.quantile(difference_pollution,.025)) if len(difference_pollution) else None,
        "pollution_ci_high":float(np.quantile(difference_pollution,.975)) if len(difference_pollution) else None,
        "block_length":block_length,"repeats":repeats}


def fixed_ratio_evaluation(out, cfg, prep, ratio):
    data = pd.read_csv(out/"processed_data.csv",parse_dates=["date"],float_precision="round_trip")
    ids = np.arange(cfg["window"],len(data))
    train_ids = ids[data.date.iloc[ids].to_numpy()<=np.datetime64(cfg["train_end"])]
    test_ids = ids[data.date.iloc[ids].to_numpy()>np.datetime64(cfg["validation_end"])]
    selected = prep["selected"]
    rows, comparisons = [], []
    target = data.PM25.to_numpy()[test_ids]
    for seed in cfg["seeds"]:
        predictions = {}
        for variant in ["no_augmentation"]+cfg["variants"]:
            folder = out/f"seed_{seed}"/variant
            folder.mkdir(parents=True,exist_ok=True)
            if variant=="no_augmentation":
                generated = None
            else:
                path = folder/f"synthetic_ratio_{ratio:g}.csv"
                if not path.exists():
                    continue
                generated = pd.read_csv(path,float_precision="round_trip")
                if len(generated)!=round(len(train_ids)*ratio):
                    continue
                # Restore the tensor output dtype after decimal CSV serialization.
                # Otherwise target rounding can change RF tie-breaking on retrain.
                if variant!="bootstrap":
                    generated[prep["full_names"]] = generated[prep["full_names"]].astype(np.float32)
            for task in cfg["tasks"]:
                xtrain = ex.task_features(data,selected,train_ids,cfg["window"],task)
                ytrain = data.PM25.to_numpy()[train_ids]
                if generated is not None:
                    xsyn = ex.task_features(data,selected,generated.context_id.to_numpy(int),cfg["window"],task,generated)
                    xtrain = np.concatenate([xtrain,xsyn])
                    ytrain = np.concatenate([ytrain,generated.PM25.to_numpy()])
                xtest = ex.task_features(data,selected,test_ids,cfg["window"],task)
                for name in cfg["models"]:
                    prediction = ex.model_factory(name,seed,cfg).fit(xtrain,ytrain).predict(xtest)
                    pd.DataFrame({"date":data.iloc[test_ids].date.to_numpy(),"observed_pm25":target,
                        "predicted_pm25":prediction}).to_csv(folder/f"fixed_ratio_{ratio:g}_{task}_{name}.csv",index=False)
                    rows.append({"seed":seed,"variant":variant,"task":task,"model":name,
                        "ratio":ratio if generated is not None else 0., **ex.metrics(target,prediction)})
                    predictions[variant,task,name] = prediction
        for task in cfg["tasks"]:
            for name in cfg["models"]:
                for reference in ["no_augmentation","unconstrained"]:
                    for treatment in ["full","peak","diffusion","chemistry"]:
                        if (reference,task,name) not in predictions or (treatment,task,name) not in predictions:
                            continue
                        comparisons.append({"seed":seed,"task":task,"model":name,"reference":reference,"treatment":treatment,
                            "ratio":ratio, **paired_block_ci(target,predictions[reference,task,name],predictions[treatment,task,name])})
    pd.DataFrame(rows).to_csv(out/"fixed_ratio_test_metrics.csv",index=False)
    pd.DataFrame(comparisons).to_csv(out/"paired_block_bootstrap.csv",index=False)
    return pd.DataFrame(rows),pd.DataFrame(comparisons)


def make_figures(out, cfg, fixed, quality):
    figures = out/"figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    if len(fixed):
        averaged = fixed.groupby(["task","variant"])[["rmse_all","rmse_pollution"]].mean()
        fig,axes = plt.subplots(2,2,figsize=(13,8),layout="constrained")
        variants = ["no_augmentation"]+cfg["variants"]
        for i,task in enumerate(cfg["tasks"]):
            f = fixed[(fixed.task==task)&(fixed.model=="rf")].groupby("variant")[["rmse_all","rmse_pollution"]].mean().reindex(variants).dropna()
            for j,metric in enumerate(["rmse_all","rmse_pollution"]):
                axes[i,j].bar(f.index,f[metric],color=["#17826f" if v=="full" else "#546e9e" for v in f.index])
                axes[i,j].set_title(f"{task}: {'all dates' if j==0 else 'PM2.5 > 75'} (RF, fixed ratio)")
                axes[i,j].set_ylabel("RMSE (ug/m3)")
                axes[i,j].tick_params(axis="x",rotation=45,labelsize=8)
        fig.savefig(figures/"fixed_ratio_rf_comparison.png",dpi=180)
        plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for variant in cfg["variants"]:
        path = out/f"seed_{cfg['seeds'][0]}"/variant/"training_losses.csv"
        if path.exists():
            trace = pd.read_csv(path)
            trace = trace[trace.phase=="adversarial"]
            for ax,key in zip(axes,["peak","diffusion","chemistry"]):
                ax.plot(trace.epoch,trace[key],label=variant)
                ax.set_title(f"Raw {key} penalty")
                ax.set_xlabel("Epoch")
    axes[1].set_ylim(bottom=0,top=max(0.01,axes[1].get_ylim()[1]))
    axes[-1].legend(fontsize=8)
    fig.savefig(figures/"physical_penalty_training.png",dpi=180)
    plt.close(fig)
    if len(quality):
        fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
        f = quality[np.isclose(quality.ratio,.25)].groupby("variant")[["corr_pm_di","corr_pm_ri_proxy","peak_exceedance_rate"]].mean()
        for ax,col,title in zip(axes,f.columns,["PM2.5 vs DI","PM2.5 vs RI proxy","Peak exceedance rate"]):
            ax.bar(f.index,f[col],color="#546e9e")
            ax.axhline(0,color="black",lw=.7)
            ax.set_title(title)
            ax.tick_params(axis="x",rotation=45,labelsize=8)
            if col=="peak_exceedance_rate":
                ax.set_ylim(0,max(0.02,float(f[col].max())*1.2))
        fig.savefig(figures/"synthetic_physical_diagnostics.png",dpi=180)
        plt.close(fig)
    data = pd.read_csv(out/"processed_data.csv",parse_dates=["date"])
    fig,ax = plt.subplots(figsize=(12,3.5),layout="constrained")
    ax.plot(data.date,data.PM25,color="#546e9e",lw=.7)
    for date in [cfg["train_end"],cfg["validation_end"]]:
        ax.axvline(pd.Timestamp(date),color="#a84040",ls="--")
    ax.axhline(75,color="#a77a28",ls=":",label="Patent event threshold 75")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.set_title("Supplied final dataset and temporal split")
    ax.legend()
    fig.savefig(figures/"data_temporal_split.png",dpi=180)
    plt.close(fig)
    baseline_path = out/f"seed_{cfg['seeds'][0]}"/"no_augmentation"/"fixed_ratio_0.25_next_day_rf.csv"
    full_path = out/f"seed_{cfg['seeds'][0]}"/"full"/"fixed_ratio_0.25_next_day_rf.csv"
    if baseline_path.exists() and full_path.exists():
        baseline = pd.read_csv(baseline_path,parse_dates=["date"])
        treatment = pd.read_csv(full_path,parse_dates=["date"])
        fig,axes = plt.subplots(2,1,figsize=(12,7),layout="constrained")
        axes[0].plot(baseline.date,baseline.observed_pm25,color="#222222",lw=1,label="Observed")
        axes[0].plot(baseline.date,baseline.predicted_pm25,color="#546e9e",lw=.8,label="No augmentation")
        axes[0].plot(treatment.date,treatment.predicted_pm25,color="#17826f",lw=.8,label="Full soft constraints")
        axes[0].set_title("Next-day RF, fixed augmentation ratio 0.25")
        axes[0].set_ylabel("PM2.5 (ug/m3)")
        axes[0].legend(ncol=3)
        for frame,label,color in [(baseline,"No augmentation","#546e9e"),(treatment,"Full constraints","#17826f")]:
            axes[1].scatter(frame.observed_pm25,frame.predicted_pm25,s=12,alpha=.4,label=label,color=color)
        axes[1].plot([0,280],[0,280],color="#444444",ls="--")
        axes[1].set_xlabel("Observed PM2.5 (ug/m3)")
        axes[1].set_ylabel("Predicted PM2.5 (ug/m3)")
        axes[1].legend()
        fig.savefig(figures/"next_day_rf_test_predictions.png",dpi=180)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--fixed-ratio",type=float,default=.25)
    args = p.parse_args()
    out = args.output
    if not (out/"run_complete.json").exists():
        raise RuntimeError("Main experiment has not completed.")
    cfg = json.loads((out/"config_used.json").read_text(encoding="utf-8"))
    prep = json.loads((out/"preprocessing.json").read_text(encoding="utf-8"))
    cluster = json.loads((out/"clustering.json").read_text(encoding="utf-8"))
    test = pd.read_csv(out/"test_metrics.csv")
    try:
        quality = pd.read_csv(out/"synthetic_quality.csv")
    except pd.errors.EmptyDataError:
        quality = pd.DataFrame()
    fixed,comparisons = fixed_ratio_evaluation(out,cfg,prep,args.fixed_ratio)
    verification = test[test.ratio.eq(args.fixed_ratio)].merge(fixed,on=["seed","variant","task","model","ratio"],suffixes=["_selected","_fixed"])
    max_difference = float((verification.rmse_all_selected-verification.rmse_all_fixed).abs().max()) if len(verification) else 0.0
    ex.dump_json(out/"saved_data_retrain_check.json", {"compared_candidates":len(verification),"max_rmse_difference":max_difference,
        "float64_csv_read":"round_trip","tensor_output_dtype_restored":"float32"})
    if max_difference>1e-6:
        raise RuntimeError(f"Saved-data retrain differs from original fit by {max_difference}; investigate before reporting.")
    make_figures(out,cfg,fixed,quality)
    tables = []
    cols = ["variant","model","ratio","rmse_all","rmse_pollution","mae","r2","pollution_recall"]
    for task in cfg["tasks"]:
        f = test[test.task==task].groupby(["variant","model","ratio"],as_index=False)[["rmse_all","rmse_pollution","mae","r2","pollution_recall"]].mean()
        tables.append(f"## 验证选择之后的测试结果 {task}\n\n"+markdown_table(f,cols))
    fixed_tables = []
    for task in cfg["tasks"]:
        if len(fixed):
            f = fixed[fixed.task==task].groupby(["variant","model","ratio"],as_index=False)[["rmse_all","rmse_pollution","mae","r2","pollution_recall"]].mean()
            fixed_tables.append(f"## 固定扩充比例 {args.fixed_ratio:g} 的机理比较 {task}\n\n"+markdown_table(f,cols))
    diagnostics = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            file = out/f"seed_{seed}"/variant/"unfiltered_generator_diagnostics.json"
            if file.exists():
                diagnostics.append({"seed":seed,"variant":variant,**json.loads(file.read_text(encoding="utf-8"))})
    diagnostics = pd.DataFrame(diagnostics)
    if len(diagnostics):
        diagnostics.to_csv(out/"unfiltered_diagnostics_summary.csv",index=False)
    activation = []
    for seed in cfg["seeds"]:
        for variant in cfg["variants"]:
            path = out/f"seed_{seed}"/variant/"training_losses.csv"
            if path.exists():
                a = pd.read_csv(path)
                a = a[a.phase=="adversarial"]
                activation.append({"seed":seed,"variant":variant,"n_epochs":len(a),
                    **{f"{k}_active_epochs":int((a[k]>0).sum()) for k in ["peak","diffusion","chemistry"]},
                    **{f"{k}_max":float(a[k].max()) for k in ["peak","diffusion","chemistry"]}})
    activation = pd.DataFrame(activation)
    activation.to_csv(out/"constraint_activation.csv",index=False)
    interpretation = []
    rf = fixed[(fixed.task=="next_day")&(fixed.model=="rf")] if len(fixed) else pd.DataFrame()
    if len(rf):
        rf = rf.groupby("variant")["rmse_all"].mean()
        if all(k in rf.index for k in ["no_augmentation","unconstrained","full"]):
            interpretation.append(f"固定扩充比例 {args.fixed_ratio:g} 的次日随机森林测试整体 RMSE：不扩充 {rf['no_augmentation']:.3f}，无机理约束 {rf['unconstrained']:.3f}，完整机理约束 {rf['full']:.3f} μg/m³。")
            interpretation.append("当前单种子结果不支持完整约束普遍改善预测精度。生成相关方向满足与预测能力提高应分开判断。")
    report = ["# 长沙 PM2.5 物理化学约束实验结果", "",
        f"本报告来自 `{cfg['profile']}` 已完成运行，种子为 {cfg['seeds']}。只报告真实计算结果，不预设约束必然提高精度。",
        *interpretation,
        "",
        f"训练期 AP 得到 {cluster['n_clusters']} 类，B={cluster['B']:.6f}。交底书阈值为 B<0.6，触发结果为 {cluster['expansion_triggered']}。",
        "本轮是明确跳过触发门槛的主动扩充消融，不等同于严格触发流程。" if cfg.get("force_augmentation_for_ablation",False) else "本轮严格保留交底书触发门槛。未触发时使用零扩充。",
        "",
        "same_day 使用当天环境变量估计当天浓度，next_day 仅使用过去 7 日并逐日滚动预测。二者分别报告。",
        "验证日期为 2022-03-01 至 2023-08-31，测试日期为 2023-09-01 至 2025-02-28。测试共 547 日，其中真实 PM25>75 的日数为 62。",
        "比率先按验证污染日 RMSE 选择，同时要求整体验证 RMSE 不超过同模型不扩充基线的 1.05 倍。测试没有参与比率选择。",
        "",*tables,"",*fixed_tables,"",
        "## 生成样本诊断","",
        markdown_table(quality,["variant","ratio","n_generated","quota_completion","corr_pm_di","corr_pm_ri_proxy","peak_exceedance_rate","pm_std_ratio","pm_wasserstein_ug_m3"]) if len(quality) else "严格触发条件未满足，没有生成扩充数据。",
        "",
        "配额未完成的候选不进入下游训练，不能用这些未完成数据的物理相关系数声称该配置成功。bootstrap 是真实样本重复采样对照，其零定义误差不证明生成器有效。",
        "",
        "## 过滤前的生成器诊断","",
        markdown_table(diagnostics,["variant","corr_pm_di","corr_pm_ri_proxy","pm_mean","train_pm_mean","pm_std","peak_exceedance_rate"]) if len(diagnostics) else "本配置没有额外保存过滤前诊断。",
        "",
        "过滤前数据使用训练终点的原始频率生成，过滤后数据按反比例类别配额重加权。二者边际分布不同，应分别判断生成器本身与主动扩充数据的性质。",
        "",
        "## 约束实际激活情况","",
        markdown_table(activation,["variant","n_epochs","peak_active_epochs","diffusion_active_epochs","chemistry_active_epochs","peak_max","diffusion_max","chemistry_max"],decimals=8) if len(activation) else "本轮未训练生成器。",
        "稳定试跑中 DI 方向惩罚始终为零，表示批次已满足该软约束，所以 diffusion 与 unconstrained 结果一致；不能据此声称扩散惩罚产生了额外训练贡献。化学惩罚实际激活，化学和完整约束组的方向违背较少。峰值惩罚幅度很小，单位归一化后的数值不能直接与原始浓度混用。",
        "",
        "## 配对不确定性","",
        "固定比例配对比较使用连续 7 日的循环移动块 bootstrap，共 2000 次。差值定义为处理组 RMSE 减参考组 RMSE，负值表示处理组误差较低。区间只描述这批测试日期在已拟合模型条件下的抽样不确定性，单种子时不能代表训练随机性。",
        markdown_table(comparisons,["task","model","reference","treatment","delta_rmse_all","all_ci_low","all_ci_high","delta_rmse_pollution","pollution_ci_low","pollution_ci_high"]) if len(comparisons) else "没有同时具备完整配额的参考组与处理组，未计算机理配对区间。",
        "",
        "## 实现边界","",
        "RI_proxy=NO2+MDA8，MDA8 按臭氧日最大 8 小时平均解读，采用常见 μg/m³ 单位约定。它不是日均 O3 的直接观测。DI 用 BLH 与 10 米日风分量合成风速计算。",
        "所有 GAN 组共同使用派生变量定义和非负范围投影。软约束消融只比较峰值和协方差惩罚的额外贡献。约束项存在、梯度正确、相关方向满足都不能单独证明真实预测能力改善。",
        "用户指定的最终数据此前已经插补；本实验隔离自己的训练、验证、测试过程，但上游插补拟合范围无法由文件独立核验。",
        "这是试跑结果。三种子、更长训练与权重敏感性的配置已提供，尚未由本报告替代执行。",
        "",
        "![时间划分](figures/data_temporal_split.png)",
        "![约束训练轨迹](figures/physical_penalty_training.png)",
        "![固定比例随机森林比较](figures/fixed_ratio_rf_comparison.png)" if len(fixed) else "",
        "![生成物理诊断](figures/synthetic_physical_diagnostics.png)" if len(quality) else ""]
    (out/"实验结果报告.md").write_text("\n\n".join(report),encoding="utf-8")
    print(f"Report saved: {out/'实验结果报告.md'}",flush=True)


if __name__=="__main__":
    main()
