"""Saved-result report: original vs natural-reference RI and sparse means.

No model fitting, checkpoint selection, or previously exposed test scoring.
"""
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
OUT = ROOT / "outputs/natural_reference_20261014"
OLD = ROOT / "outputs/class_consistency_20261013"
PROFILES = ["original_direction_baseline", "natural_reference_ri", "natural_reference_ri_sparse_means"]
LABELS = {"original_direction_baseline": "原方向约束", "natural_reference_ri": "自然频率RI", "natural_reference_ri_sparse_means": "自然频率RI＋稀疏均值"}
FOLDS = ["main", "historical_2020", "historical_2021"]
FOLD_LABELS = {"main": "主折", "historical_2020": "2020折", "historical_2021": "2021折"}


def load_synthetic(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    frame[joint.FULL_NAMES] = frame[joint.FULL_NAMES].astype(np.float32)
    return frame


def table(frame):
    return frame.to_markdown(index=False, floatfmt=".4f")


def main():
    completion = json.loads((OUT / "natural_reference_complete.json").read_text(encoding="utf-8"))
    assert completion["completed"]
    metrics = pd.read_csv(OUT / "validation_metrics.csv", float_precision="round_trip")
    baseline = pd.read_csv(OUT / "reference_gan_metrics.csv", float_precision="round_trip")
    reference = pd.read_csv(OUT / "reference_metrics.csv", float_precision="round_trip")
    real = reference[reference.role == "no_augmentation"].copy()
    real["profile"], real["checkpoint_strategy"] = "real_only", "final"
    bootstrap = reference[reference.role == "bootstrap"].copy()
    bootstrap["profile"], bootstrap["checkpoint_strategy"] = "bootstrap", "final"
    combined = pd.concat([real, bootstrap, baseline, metrics], ignore_index=True)
    assert not combined.duplicated(["fold", "seed", "profile", "checkpoint_strategy", "kind"]).any()
    summary = combined.groupby(["fold", "profile", "checkpoint_strategy", "kind"])[["rmse_all", "rmse_pollution", "bias_pollution"]].agg(["mean", "std", "count"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    summary.to_csv(OUT / "three_seed_prediction_summary.csv", index=False)
    primary = combined[combined.checkpoint_strategy == "final"]
    pairs = []
    for before, after in [("real_only", "natural_reference_ri"), ("real_only", "natural_reference_ri_sparse_means"),
                          (PROFILES[0], PROFILES[1]), (PROFILES[1], PROFILES[2])]:
        a = primary[primary.profile == before]
        b = primary[primary.profile == after]
        merged = a.merge(b, on=["fold", "seed", "kind"], suffixes=("_before", "_after"), validate="one_to_one")
        for row in merged.to_dict("records"):
            pairs.append(dict(fold=row["fold"], seed=row["seed"], kind=row["kind"], before=before, after=after,
                delta_rmse_all_pct=100*(row["rmse_all_after"]/row["rmse_all_before"]-1),
                delta_rmse_pollution_pct=100*(row["rmse_pollution_after"]/row["rmse_pollution_before"]-1)))
    paired = pd.DataFrame(pairs)
    paired.to_csv(OUT / "paired_fixed100_comparisons.csv", index=False)
    paired_summary = paired.groupby(["fold", "kind", "before", "after"])[["delta_rmse_all_pct", "delta_rmse_pollution_pct"]].agg(["mean", "std", "count"])
    paired_summary.columns = [f"{a}_{b}" for a, b in paired_summary.columns]
    paired_summary.reset_index().to_csv(OUT / "paired_fixed100_summary.csv", index=False)
    q = pd.read_csv(OUT / "accepted_quality.csv", float_precision="round_trip")
    quality = q.groupby(["profile", "checkpoint_strategy"])[["quota_complete", "original_physics_passed", "reference_constraint_passed"]].agg(["sum", "count"])
    quality.to_csv(OUT / "direction_qualification_counts.csv")

    data = pd.read_csv(ROOT / "data/supplied_data.csv", float_precision="round_trip")
    data["date"] = pd.to_datetime(data.Date.astype(str), format="%Y%m%d")
    data = ex.engineer(data)
    class_rows, bucket_rows, natural_rows = [], [], []
    for fold in FOLDS:
        prep = json.loads((OUT / f"fold_{fold}/fold_preprocessing.json").read_text(encoding="utf-8"))
        quota = json.loads((OUT / f"fold_{fold}/quota_capped_inverse.json").read_text(encoding="utf-8"))
        quotas = np.array(quota["quotas"])
        labels = pd.read_csv(OUT / f"fold_{fold}/eligible_training_clusters.csv")
        train = data[data.date <= pd.Timestamp(prep["train_end"])].reset_index(drop=True)
        actual = train.iloc[labels.endpoint_id.to_numpy()].reset_index(drop=True)
        for seed in [42, 2026, 3407]:
            for profile in PROFILES:
                base = OLD / f"fold_{fold}/seed_{seed}/class_and_moments" if profile == PROFILES[0] else OUT / f"fold_{fold}/seed_{seed}/{profile}"
                for strategy in ["final", "training_selected"]:
                    path = base / strategy / "synthetic.csv"
                    if not path.exists():
                        continue
                    fake = load_synthetic(path)
                    meta = dict(fold=fold, seed=seed, profile=profile, checkpoint_strategy=strategy)
                    buckets, classes = diagnostics.class_and_bucket_statistics(fake, actual, labels.cluster.to_numpy(), quotas, meta)
                    class_rows.extend(classes); bucket_rows.extend(buckets)
                    counts = np.asarray(quota["eligible_counts"])
                    assigned = fake.requested_cluster.to_numpy(int)
                    observed = np.bincount(assigned, minlength=len(quotas))
                    if (observed > 0).all():
                        weights = counts[assigned]/observed[assigned]
                        weights /= weights.sum()
                        y, ri = fake.PM25.to_numpy(float), fake.RI_proxy.to_numpy(float)
                        y, ri = y-weights@y, ri-weights@ri
                        covariance = weights@(y*ri)
                        corr = covariance/np.sqrt((weights@(y*y))*(weights@(ri*ri)))
                        natural_rows.append(dict(**meta, natural_ri_corr=corr, original_ri_corr=fake.PM25.corr(fake.RI_proxy),
                            natural_effective_sample_size=1/(weights@weights), maximum_row_weight=weights.max()))
    details = pd.DataFrame(class_rows)
    buckets = pd.DataFrame(bucket_rows)
    natural = pd.DataFrame(natural_rows)
    details.to_csv(OUT / "accepted_class_fidelity.csv", index=False)
    buckets.to_csv(OUT / "accepted_bucket_fidelity.csv", index=False)
    natural.to_csv(OUT / "accepted_reference_diagnostics.csv", index=False)
    fidelity_summary = buckets.groupby(["fold", "profile", "checkpoint_strategy", "bucket", "field"])[["within_std_ratio", "quota_weighted_mean_shift", "quota_weighted_absolute_class_mean_shift"]].agg(["mean", "std", "count"])
    fidelity_summary.columns = [f"{a}_{b}" for a, b in fidelity_summary.columns]
    fidelity_summary = fidelity_summary.reset_index()
    fidelity_summary.to_csv(OUT / "three_seed_fidelity_summary.csv", index=False)

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12})
    figdir = OUT / "figures"; figdir.mkdir(exist_ok=True)
    colors = ["#627A91", "#2C83A5", "#B86D35"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    plot_profiles = ["real_only"]+PROFILES
    names = ["真实数据"]+[LABELS[p] for p in PROFILES]
    for k, fold in enumerate(FOLDS):
        subset = primary[(primary.fold == fold) & (primary.kind == "svr")]
        for r, metric in enumerate(["rmse_all", "rmse_pollution"]):
            ax = axes[r, k]
            for j, profile in enumerate(plot_profiles):
                values = subset[subset.profile == profile][metric].to_numpy()
                if len(values) != 3:
                    ax.text(j, .5, f"仅{len(values)}/3种子", transform=ax.get_xaxis_transform(), ha="center", fontsize=10)
                    continue
                ax.errorbar(j, values.mean(), yerr=values.std(ddof=1), fmt="o", capsize=4, color=(["#273A47"]+colors)[j])
                ax.scatter(j+np.linspace(-.07, .07, len(values)), values, s=14, color=(["#273A47"]+colors)[j], alpha=.6)
            ax.set_xticks(range(4), names, rotation=20, ha="right")
            ax.set_title(f"{FOLD_LABELS[fold]} · {'整体' if r == 0 else '污染日'} RMSE")
            ax.grid(axis="y", alpha=.2); ax.set_ylabel("μg/m³")
    fig.suptitle("固定 epoch100：自然频率 RI 与稀疏化学均值对照\n三种子均值 ± 标准差；污染日为真实 PM25 > 75", fontsize=16)
    fig.savefig(figdir / "prediction_comparison.png", dpi=220); plt.close(fig)

    rare = fidelity_summary[(fidelity_summary.checkpoint_strategy == "final") & (fidelity_summary.bucket == "moment_excluded_N_lt_10") & (fidelity_summary.field == "RI_proxy")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), constrained_layout=True)
    x = np.arange(3)
    for j, profile in enumerate(PROFILES):
        vals = rare[rare.profile == profile].set_index("fold").reindex(FOLDS)
        for ax, field in zip(axes, ["quota_weighted_mean_shift", "quota_weighted_absolute_class_mean_shift"]):
            ax.bar(x+(j-1)*.24, vals[f"{field}_mean"], width=.22, color=colors[j], label=LABELS[profile])
            ax.errorbar(x+(j-1)*.24, vals[f"{field}_mean"], yerr=vals[f"{field}_std"], fmt="none", color="#333333", capsize=3)
            ax.set_xticks(x, [FOLD_LABELS[f] for f in FOLDS]); ax.grid(axis="y", alpha=.15)
            ax.set_ylabel("μg/m³"); ax.axhline(0, color="#888888", lw=.8)
    axes[0].set_title("稀疏类 RI 均值净偏移"); axes[1].set_title("稀疏类 RI 均值绝对偏移")
    axes[0].legend(fontsize=10)
    fig.suptitle("类别真实端点数 < 10；配额加权；固定 epoch100\nRI = NO2 + MDA8 代理，误差线为三种子标准差", fontsize=15)
    fig.savefig(figdir / "sparse_ri_fidelity.png", dpi=220); plt.close(fig)

    svr = summary[(summary.checkpoint_strategy == "final") & (summary.kind == "svr")].copy()
    rows = []
    for fold in FOLDS:
        subset = svr[svr.fold == fold].set_index("profile")
        ref = subset.loc["real_only"]
        for p in ["real_only"]+PROFILES:
            if p not in subset.index:
                rows.append(dict(训练折=FOLD_LABELS[fold], 配置=LABELS.get(p,p), 有效种子数=0,
                    整体RMSE=np.nan,污染日RMSE=np.nan,整体变化百分比=np.nan,污染日变化百分比=np.nan))
                continue
            row = subset.loc[p]
            valid = int(row.rmse_all_count) == 3
            rows.append(dict(训练折=FOLD_LABELS[fold], 配置="真实数据" if p == "real_only" else LABELS[p],
                有效种子数=int(row.rmse_all_count),
                整体RMSE=row.rmse_all_mean if valid else np.nan, 污染日RMSE=row.rmse_pollution_mean if valid else np.nan,
                整体变化百分比=100*(row.rmse_all_mean/ref.rmse_all_mean-1) if valid else np.nan,
                污染日变化百分比=100*(row.rmse_pollution_mean/ref.rmse_pollution_mean-1) if valid else np.nan))
    display = pd.DataFrame(rows)
    rare_display = rare[["fold", "profile", "quota_weighted_mean_shift_mean", "quota_weighted_absolute_class_mean_shift_mean"]].copy()
    counts = q.groupby(["profile", "checkpoint_strategy"])[["quota_complete", "original_physics_passed", "reference_constraint_passed"]].sum().reset_index()
    report = f"""# 自然参考 RI 约束与稀疏化学均值实验

这轮优化专门检验过采样分布改变 RI 相关方向的问题。原交底书的相关筛选阈值 0.3、B 触发阈值 0.6 均未修改，原实验结果保留。新 RI 约束仍要求正向，但参考分布改为真实训练端点的类别频率；这是明确的方法扩展。

## 实际完成

- 新训练 {completion['new_gans']} 个 GAN，三个训练折、三个随机种子、两种新增配置。
- 实际拟合 {completion['new_prediction_fits']} 个预测器，保存 {completion['prediction_rows']} 条指标，其中 {completion['prediction_copies']} 条复用同一个检查点拟合。
- 固定 epoch100 是主要比较；训练 A 库选检查点是次要结果，B 库只审计，不重选。
- 未对旧测试期重新评分，原 Excel 保持不变。

## 方法及受控对照

1. 原方向约束：复用上一轮 class_and_moments，RI 在实际生成配额分布上要求非负。
2. 自然频率 RI：仅替换 RI 软损失和训练选模资格的参考分布；生成批量各行重要性权重为 n_c/q_c，n_c 使用可构造连续7日历史的真实端点数。DI 仍按生成配额约束负向。
3. 自然频率 RI＋稀疏均值：在第2项上，对 2≤n_c<10 的类别额外匹配 NO2、MDA8 的真实均值。按 n_c/10 降低可靠度，误差按自然训练标准差归一化，两字段等权，新增系数固定为1.0，不拟合稀疏类方差。

峰值上界、物理域、WS/DI/RI 代数关系、类别一致性100、已有类内矩0.1、全局矩5、重构2、GAN结构、5%配额及预测器样本权重0.25均保持一致。共有峰值硬边界使软峰值损失仍为零。损失中的旧 chemistry 列仅用于诊断，新总损失使用 reference_chemistry 替换该项。

## 固定 epoch100 的 SVR 结果

数值是三个种子的均值。百分比按均值 RMSE 对比计算，负值表示误差降低；逐种子配对变化另存 CSV。所有结果属于已反复使用的时间验证，不能视作独立盲测。

{table(display)}

其他 RF/HGB 结果见 three_seed_prediction_summary.csv，不能只用最有利模型概括全部结果。

## 两套约束资格

original_physics_passed 保留原生成集整体 DI≤0、RI≥0 的检查。reference_constraint_passed 使用相同 DI 和硬边界，但 RI 按自然类别频率重加权。新资格通过不等于原资格通过。

{table(counts)}

自然参考频率恢复的是类别比例，并不恢复完整真实联合分布、时间顺序或化学机制。最终生成集合有效样本量约55、32、37，低于实际生成总数128、91、109；稀少配额的常见类权重较大，方向存在抽样波动，实验没有反复更换生成种子来追求通过。

## 稀疏类别 RI 保真度

固定末轮各类别真实端点数<10。净偏移可能因正负抵消而小，因此同时报告类别均值绝对偏移；RI=NO2+MDA8，仅是现有代理假设。

{table(rare_display)}

所有类别、字段、类内宽度及相同有限配额真实重采样期望基准保存在 accepted_class_fidelity.csv 和 accepted_bucket_fidelity.csv。即使均值偏移改善，也不能推断化学真实性已经证明。

## 决策边界

不覆盖旧预测候选，所有新模型作为受控研究结果保存。新参考分布的意义主要由配对预测误差、稀疏化学绝对偏移、类内宽度、两套方向门槛共同判断；当前这组实验不会按验证误差重新选择 GAN 训练检查点或改门槛。

独立审计结果见 natural_reference_integrity_audit.json。特征筛选阈值敏感性属于另外一份训练集审计，未与这轮 GAN 改动混合。
"""
    (OUT / "自然参考RI与稀疏化学均值实验报告.md").write_text(report, encoding="utf-8")
    (ROOT.parent / "本轮优化结果_自然参考RI与稀疏化学均值.md").write_text(report, encoding="utf-8")
    print(display.to_string(index=False))
    print("\nSparse RI mean fidelity:"); print(rare_display.to_string(index=False))
    print("\nDirection qualifications:"); print(counts.to_string(index=False))
    (OUT / "report_complete.json").write_text(json.dumps(dict(completed=True, saved_results_only=True,
        no_model_fitting=True, no_new_checkpoint_selection=True, figures=2), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
