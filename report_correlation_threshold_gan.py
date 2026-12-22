"""Saved-result report of the separate .20 correlation-threshold GAN trial."""
from pathlib import Path
import json

import run_experiment as ex
import full_environment_gan as joint
import diagnose_class_consistency as diagnostics
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/correlation_threshold_gan_20261014"
OLD = ROOT / "outputs/class_consistency_20261013"
FOLDS = ["main", "historical_2020", "historical_2021"]
LABELS = {"main": "主折", "historical_2020": "2020折", "historical_2021": "2021折"}


def main():
    # The runner's exact completion filename is agreed before execution.
    complete = json.loads((OUT / "correlation_threshold_gan_complete.json").read_text(encoding="utf-8"))
    assert complete["completed"]
    new = pd.read_csv(OUT / "validation_metrics.csv", float_precision="round_trip")
    baseline = pd.read_csv(OLD / "validation_metrics.csv", float_precision="round_trip")
    baseline = baseline[baseline.profile == "class_and_moments"].copy()
    baseline["comparison_arm"] = "threshold_0.30"
    new["comparison_arm"] = "threshold_0.20"
    reference = pd.read_csv(OUT / "reference_metrics.csv", float_precision="round_trip")
    real = reference[reference.role == "no_augmentation"].copy()
    real["comparison_arm"], real["checkpoint_strategy"] = "real_only", "final"
    bootstrap = reference[reference.role == "bootstrap"].copy()
    bootstrap["comparison_arm"], bootstrap["checkpoint_strategy"] = "matched_bootstrap_0.20", "final"
    combined = pd.concat([real, bootstrap, baseline, new], ignore_index=True)
    summary = combined.groupby(["fold", "comparison_arm", "checkpoint_strategy", "kind"])[["rmse_all", "rmse_pollution", "bias_pollution"]].agg(["mean", "std", "count"])
    summary.columns = [f"{a}_{b}" for a,b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / "three_seed_prediction_summary.csv", index=False)
    final = summary[(summary.checkpoint_strategy == "final") & (summary.kind == "svr")]
    display = []
    for fold in FOLDS:
        by_arm = final[final.fold == fold].set_index("comparison_arm")
        real_ref = by_arm.loc["real_only"]
        for arm in ["real_only", "matched_bootstrap_0.20", "threshold_0.30", "threshold_0.20"]:
            if arm not in by_arm.index:
                display.append(dict(训练折=LABELS[fold],配置=arm,有效种子数=0,
                    整体RMSE=np.nan,污染日RMSE=np.nan,整体变化百分比=np.nan,污染日变化百分比=np.nan))
                continue
            row = by_arm.loc[arm]
            valid = int(row.rmse_all_count) == 3
            display.append(dict(训练折=LABELS[fold],配置={"real_only":"真实数据","matched_bootstrap_0.20":"0.20配额真实重采样","threshold_0.30":"原筛选0.30","threshold_0.20":"新筛选0.20"}[arm],
                有效种子数=int(row.rmse_all_count),
                整体RMSE=row.rmse_all_mean if valid else np.nan,污染日RMSE=row.rmse_pollution_mean if valid else np.nan,
                整体变化百分比=100*(row.rmse_all_mean/real_ref.rmse_all_mean-1) if valid else np.nan,
                污染日变化百分比=100*(row.rmse_pollution_mean/real_ref.rmse_pollution_mean-1) if valid else np.nan))
    display = pd.DataFrame(display)
    display.to_csv(OUT / "svr_fixed100_display.csv", index=False)
    paired = baseline[baseline.checkpoint_strategy == "final"].merge(new[new.checkpoint_strategy == "final"],
        on=["fold","seed","kind"],suffixes=("_before","_after"),validate="one_to_one")
    for metric in ["rmse_all", "rmse_pollution"]:
        paired[f"delta_{metric}_pct"] = 100*(paired[f"{metric}_after"]/paired[f"{metric}_before"]-1)
    paired.to_csv(OUT / "paired_fixed100_threshold_comparisons.csv", index=False)
    quality = pd.read_csv(OUT / "accepted_quality.csv", float_precision="round_trip")
    counts = quality.groupby("checkpoint_strategy")[["passed", "quota_complete", "finite"]].agg(["sum","count"])
    counts.to_csv(OUT / "original_direction_pass_counts.csv")

    data = pd.read_csv(ROOT / "data/supplied_data.csv",float_precision="round_trip")
    data["date"] = pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    data = ex.engineer(data)
    fidelity_rows, class_rows = [], []
    for fold in FOLDS:
        for arm, source in [("threshold_0.30",OLD),("threshold_0.20",OUT)]:
            prep = json.loads((source / f"fold_{fold}/fold_preprocessing.json").read_text(encoding="utf-8"))
            quota = json.loads((source / f"fold_{fold}/quota_capped_inverse.json").read_text(encoding="utf-8"))
            labels = pd.read_csv(source / f"fold_{fold}/eligible_training_clusters.csv")
            train = data[data.date<=pd.Timestamp(prep["train_end"])].reset_index(drop=True)
            real_rows = train.iloc[labels.endpoint_id.to_numpy()].reset_index(drop=True)
            for seed in [42,2026,3407]:
                # New runner places its sole profile under the agreed name.
                profile = "class_and_moments" if arm == "threshold_0.30" else "correlation_0.20"
                path = source / f"fold_{fold}/seed_{seed}/{profile}/final/synthetic.csv"
                if not path.exists():
                    continue
                frame = pd.read_csv(path,float_precision="round_trip")
                frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
                meta = dict(fold=fold,seed=seed,comparison_arm=arm,checkpoint_strategy="final")
                buckets,classes = diagnostics.class_and_bucket_statistics(frame,real_rows,labels.cluster.to_numpy(),np.array(quota["quotas"]),meta)
                fidelity_rows.extend(buckets);class_rows.extend(classes)
    fidelity = pd.DataFrame(fidelity_rows)
    fidelity.to_csv(OUT / "accepted_fixed100_fidelity.csv",index=False)
    pd.DataFrame(class_rows).to_csv(OUT / "accepted_fixed100_class_fidelity.csv",index=False)
    fidelity_summary = fidelity.groupby(["fold","comparison_arm","bucket","field"])[["within_std_ratio","quota_weighted_mean_shift","quota_weighted_absolute_class_mean_shift"]].agg(["mean","std","count"])
    fidelity_summary.columns = [f"{a}_{b}" for a,b in fidelity_summary.columns]
    fidelity_summary.reset_index().to_csv(OUT / "three_seed_fidelity_summary.csv",index=False)

    plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],"axes.unicode_minus":False,"font.size":12})
    fig,axes=plt.subplots(1,2,figsize=(13,5.8),constrained_layout=True)
    for ax,metric in zip(axes,["rmse_all","rmse_pollution"]):
        for k,arm in enumerate(["threshold_0.30","threshold_0.20"]):
            subset=final[final.comparison_arm==arm].set_index("fold").reindex(FOLDS)
            reference_vals=final[final.comparison_arm=="real_only"].set_index("fold").reindex(FOLDS)
            delta=100*(subset[f"{metric}_mean"]/reference_vals[f"{metric}_mean"]-1)
            delta=delta.where(subset[f"{metric}_count"]==3)
            ax.bar(np.arange(3)+(k-.5)*.3,delta,width=.28,label=arm.replace("threshold_","筛选阈值 "),color=["#627A91","#B86D35"][k])
        ax.axhline(0,color="#444444",lw=.9);ax.grid(axis="y",alpha=.15)
        ax.set_xticks(range(3),[LABELS[f] for f in FOLDS]);ax.set_ylabel("相对真实数据 RMSE 变化 / %")
        ax.set_title("整体误差" if metric=="rmse_all" else "污染日误差")
    axes[0].legend()
    fig.suptitle("独立阈值对照：保留原 DI/RI 方向约束\n固定 epoch100 · SVR三种子均值 · 负值表示改善",fontsize=15)
    figures=OUT/"figures";figures.mkdir(exist_ok=True)
    fig.savefig(figures/"threshold_prediction_comparison.png",dpi=220);plt.close(fig)
    report=f"""# 特征筛选阈值 0.20 的 GAN 实测对照

该实验独立于自然参考RI实验。只将相关筛选门槛0.30改成0.20，保留原配额生成集DI非正、RI非负要求，以及类别一致性/类内矩配置。该阈值是明确的方法扩展；B<0.6触发规则未改变，三折仍属于强制扩充研究分支。

选择0.20的原因来自预先固定的0.20/0.25/0.30训练集审计：它使三折精确类均值/标准差与全局RI正向约束的协方差上界U均非负。这只撤销二阶不可能性证据，不证明完整物理、类别及联合分布可同时实现。未用验证误差选择0.20，也未修改已经运行的自然参考实验。

实际完成数见 correlation_threshold_gan_complete.json；本实验预定新训练9个GAN，三折×三种子。另外拟合27个相同0.20配额的真实重采样预测器，用于检验GAN内容是否优于单纯重采样；没有用旧0.30配额的重采样冒充该对照。主要比较固定epoch100，A训练探针选模只作次要结果，失败配额和门槛均保留。

## SVR主要结果

以下是三种子均值。百分比相对同折真实数据基准，负值代表改善，逐种子配对另存CSV。

{display.to_markdown(index=False,floatfmt='.4f')}

## 原物理与配额资格

{counts.to_markdown(floatfmt='.0f')}

预测器使用相同20个环境变量和同一批时间验证数据，任务为当日浓度估计。阈值改变了AP环境变量、类别、配额、类目标与margin校准；这是改变筛选阈值造成的完整流程效果，不能将变化归结为某个单独类内矩。

类内保真度按各自AP划分统计，类别数量和稀疏类别支持度已改变，所以两个划分的类内宽度/稀疏类漂移不属于同一固定类别的直接配对。所有细节见 accepted_fixed100_fidelity.csv 和 three_seed_fidelity_summary.csv。

本实验没有重新对旧测试期评分；原Excel保持不变。已反复使用的验证集只能支持探索性比较，原阈值及旧预测候选继续保留。
"""
    (OUT/"筛选阈值0.20实测结果.md").write_text(report,encoding="utf-8")
    print(display.to_string(index=False));print(counts.to_string())


if __name__=="__main__":main()
