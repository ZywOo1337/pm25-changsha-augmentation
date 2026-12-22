"""Report the frozen class-consistency / within-class-moment GAN study.

This module reads recorded outcomes only. It never fits predictors, generates
samples, selects a new checkpoint, changes a loss weight, or scores the test
period. Incomplete planned cohorts retain failures and receive no three-seed
mean. Fixed epoch 100 is the primary matched loss comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Keep sklearn ahead of torch on this Windows host, as in the experiment.
import run_experiment as ex
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
SEEDS = {42, 2026, 3407}
FOLDS = ["main", "historical_2020", "historical_2021"]
KINDS = ["rf", "hgb", "svr"]
PROFILES = ["baseline", "class_only", "class_and_moments"]
NEW_PROFILES = PROFILES[1:]
STRATEGIES = ["final", "training_selected"]
METRICS = ["rmse_all", "rmse_pollution", "mae", "bias_pollution", "score"]
LABELS = {"main": "主验证期", "historical_2020": "2020 前向期", "historical_2021": "2021 前向期"}
PROFILE_LABELS = {"baseline": "原限额低重构 GAN", "class_only": "加入类别一致性", "class_and_moments": "类别一致性＋类内矩"}
COLORS = {"baseline": "#9CAABA", "class_only": "#377F91", "class_and_moments": "#CF8D40"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def bools(values):
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}" if pd.notna(value) and np.isfinite(float(value)) else "缺失"


def complete(frame):
    return len(frame) == 3 and set(frame.seed.astype(int)) == SEEDS and not frame.seed.duplicated().any()


def aggregate(frame, keys):
    """Only exactly the three frozen seeds can supply a group mean."""
    rows = []
    for names, group in frame.groupby(keys, dropna=False, sort=True):
        if not isinstance(names, tuple):
            names = (names,)
        r = dict(zip(keys, names))
        full = complete(group)
        r.update(n_available=len(group), expected_seeds=3, all_three_available=full,
                 available_seeds=",".join(str(s) for s in sorted(group.seed.astype(int))))
        if "physics_passed" in group:
            r["n_physics_passed"] = int(bools(group.physics_passed).sum())
            r["all_three_physical"] = bool(full and r["n_physics_passed"] == 3)
        for metric in METRICS:
            if metric not in group:
                continue
            vals = pd.to_numeric(group[metric], errors="coerce")
            valid = full and np.isfinite(vals.to_numpy()).all()
            r[metric + "_mean"] = float(vals.mean()) if valid else np.nan
            r[metric + "_std"] = float(vals.std(ddof=1)) if valid else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def paired(after, before, name):
    keys = ["fold", "seed", "kind", "checkpoint_strategy"]
    merged = after.merge(before, on=keys, suffixes=("_after", "_before"), validate="one_to_one")
    before_physical_check_applicable = "physics_passed" in before.columns
    rows = []
    for r in merged.to_dict("records"):
        row = {key: r[key] for key in keys}
        row.update(comparison=name, profile=r.get("profile_after"),
                   before_profile=r.get("profile_before", r.get("role_before")),
                   checkpoint_epoch=r.get("checkpoint_epoch_after", r.get("checkpoint_epoch")),
                   # A real-data reference has no physics_passed column. In that
                   # merge pandas leaves the after field unsuffixed, rather than
                   # creating physics_passed_after. Preserve its recorded value.
                   physics_passed=r.get("physics_passed_after", r.get("physics_passed", False)),
                   before_physical_check_applicable=before_physical_check_applicable,
                   before_physics_passed=r.get("physics_passed_before") if before_physical_check_applicable else None)
        for metric in METRICS:
            a, b = r.get(metric + "_after"), r.get(metric + "_before")
            if a is not None and b is not None:
                row[metric + "_after"] = a
                row[metric + "_before"] = b
                row["delta_" + metric] = a - b
                row["relative_" + metric + "_pct"] = (a / b - 1) * 100 if b else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_pairs(frame):
    keys = ["comparison", "profile", "fold", "kind", "checkpoint_strategy"]
    rows = []
    if frame.empty:
        return pd.DataFrame()
    for names, group in frame.groupby(keys, dropna=False, sort=True):
        r = dict(zip(keys, names))
        full = complete(group)
        passed = int(bools(group.physics_passed).sum())
        before_passed = int(bools(group.before_physics_passed).sum())
        before_applicable = bool(bools(group.before_physical_check_applicable).all())
        r.update(n_paired=len(group), expected_seeds=3, all_three_paired=full,
                 n_physics_passed=passed, n_before_physics_passed=before_passed,
                 all_three_physical=bool(full and passed == 3),
                 before_physical_check_applicable=before_applicable,
                 both_arms_three_physical=bool(full and before_applicable and passed == 3 and before_passed == 3),
                 available_seeds=",".join(str(s) for s in sorted(group.seed.astype(int))))
        for metric in METRICS:
            a, b = metric + "_after", metric + "_before"
            if a not in group or b not in group:
                continue
            va, vb = pd.to_numeric(group[a], errors="coerce"), pd.to_numeric(group[b], errors="coerce")
            valid = full and np.isfinite(va.to_numpy()).all() and np.isfinite(vb.to_numpy()).all()
            r[a + "_mean"] = float(va.mean()) if valid else np.nan
            r[b + "_mean"] = float(vb.mean()) if valid else np.nan
            r["delta_" + metric + "_mean"] = float((va - vb).mean()) if valid else np.nan
            r["relative_" + metric + "_pct"] = float((va.mean() / vb.mean() - 1) * 100) if valid and vb.mean() else np.nan
            r["n_" + metric + "_improved"] = int((va < vb).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def quality_summary(quality):
    rows = []
    for fold in FOLDS:
        for profile in PROFILES:
            for strategy in STRATEGIES:
                g = quality[(quality.fold == fold) & (quality.profile == profile) & (quality.checkpoint_strategy == strategy)]
                r = dict(fold=fold, profile=profile, checkpoint_strategy=strategy,
                         n_outcomes=len(g), expected_seeds=3, all_three_recorded=complete(g),
                         available_seeds=",".join(str(s) for s in sorted(g.seed.astype(int))))
                for name in ["passed", "quota_complete", "finite", "selected_checkpoint_available", "domain_passed"]:
                    r["n_" + name] = int(bools(g[name]).sum()) if name in g else 0
                r["n_physics_failed"] = len(g) - r["n_passed"]
                r["n_positive_DI"] = int((pd.to_numeric(g.get("corr_pm_di", pd.Series(dtype=float)), errors="coerce") > 0).sum())
                r["n_negative_RI"] = int((pd.to_numeric(g.get("corr_pm_ri_proxy", pd.Series(dtype=float)), errors="coerce") < 0).sum())
                rows.append(r)
    return pd.DataFrame(rows)


def references(out):
    """Prefer the driver's recorded references; accept the frozen old cohort."""
    previous = ROOT / "outputs" / "capped_recon2_physics_20261013"
    metric_path = out / "reference_gan_metrics.csv"
    quality_path = out / "reference_gan_quality.csv"
    if metric_path.exists() != quality_path.exists():
        raise RuntimeError("GAN reference metrics and quality must be recorded together.")
    if metric_path.exists():
        metrics = pd.read_csv(metric_path, float_precision="round_trip")
        quality = pd.read_csv(quality_path, float_precision="round_trip")
    else:
        metrics = pd.read_csv(previous / "validation_metrics.csv", float_precision="round_trip")
        quality = pd.read_csv(previous / "accepted_quality.csv", float_precision="round_trip")
        for name, frame in [("metrics", metrics), ("quality", quality)]:
            selected = frame[np.isclose(frame.physics_weight, .2) & frame.checkpoint_strategy.isin(["final", "dense_selected"])].copy()
            selected["checkpoint_strategy"] = selected.checkpoint_strategy.replace({"dense_selected": "training_selected"})
            selected["profile"] = "baseline"
            selected["source_batch"] = str(previous)
            selected["fit_reused"] = True
            if name == "metrics":
                metrics = selected
            else:
                quality = selected
    for frame in [metrics, quality]:
        if "profile" not in frame:
            frame["profile"] = "baseline"
        if not frame.profile.eq("baseline").all():
            raise RuntimeError("GAN reference must have only the baseline profile.")
        frame["checkpoint_strategy"] = frame.checkpoint_strategy.replace({"dense_selected": "training_selected"})
    return metrics, quality


def make_figures(out, pairs, qsum):
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [next((f for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"] if f in available), "DejaVu Sans")]
    plt.rcParams["axes.unicode_minus"] = False
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    data = pairs[(pairs.comparison == "vs_no_augmentation") & (pairs.checkpoint_strategy == "final")]
    for column, kind in enumerate(KINDS):
        for row, metric in enumerate(["rmse_all", "rmse_pollution"]):
            ax = axes[row, column]
            for i, profile in enumerate(PROFILES):
                vals, counts = [], []
                for fold in FOLDS:
                    group = data[(data.fold == fold) & (data.kind == kind) & (data.profile == profile)]
                    vals.append(float(group.iloc[0]["relative_" + metric + "_pct"]) if len(group) else np.nan)
                    counts.append(int(group.iloc[0].n_paired) if len(group) else 0)
                bars = ax.bar(np.arange(3) + (i - 1) * .25, vals, width=.23, color=COLORS[profile], label=PROFILE_LABELS[profile])
                for bar, value, count in zip(bars, vals, counts):
                    if not np.isfinite(value):
                        ax.text(bar.get_x() + bar.get_width()/2, .94, f"缺 {3-count} 种子",
                                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7)
            ax.axhline(0, color="#66717D", linewidth=.8)
            ax.set_xticks(np.arange(3), ["主验证期", "2020", "2021"])
            # NaN-height bars do not reliably expand matplotlib's data limits.
            # Keep room for the missing-baseline annotation at the first group.
            ax.set_xlim(-.65, 2.6)
            ax.set_title(kind.upper() + ("：整体" if row == 0 else "：污染日"))
            ax.set_ylabel("相对真实数据基线 RMSE 变化（%）")
            ax.grid(axis="y", alpha=.18)
            lo, hi = ax.get_ylim()
            pad = max((hi - lo) * .18, .03)
            ax.set_ylim(lo - pad, hi + pad)
    axes[0, 0].legend(loc="best", fontsize=7)
    fig.suptitle("固定第 100 轮：完整三种子均值；负值代表 RMSE 降低\n实际生成未通过物理门槛的完整组保留为诊断，候选资格另列", fontsize=12)
    fig.savefig(figures / "fixed100_prediction_change.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for row, strategy in enumerate(STRATEGIES):
        for ax, fold in zip(axes[row], FOLDS):
            data = qsum[(qsum.fold == fold) & (qsum.checkpoint_strategy == strategy)].set_index("profile")
            vals = [int(data.loc[p, "n_passed"]) for p in PROFILES]
            bars = ax.bar(np.arange(3), vals, width=.65, color=[COLORS[p] for p in PROFILES])
            for bar, value in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, value + .08, f"{value}/3", ha="center", fontsize=10)
            ax.set_xticks(np.arange(3), ["原 GAN", "＋类别", "＋类别与矩"])
            ax.set_ylim(0, 3.6)
            ax.set_yticks([0, 1, 2, 3])
            ax.set_title(LABELS[fold] + ("：固定100轮" if strategy == "final" else "：训练 A 选择"))
            ax.set_ylabel("完整配额且全部物理检查通过的种子数")
            ax.grid(axis="y", alpha=.18)
    fig.suptitle("全部计划种子保留：失败未被排除，也未用验证误差重新选模")
    fig.savefig(figures / "physical_success_counts.png", dpi=170)
    plt.close(fig)


def report(out):
    status = read_json(out / "class_consistency_complete.json")
    if not status.get("completed"):
        raise RuntimeError("Report requires a completed frozen experiment.")
    protocol = read_json(out / "protocol_before_training.json")["protocol"]
    new_metrics = pd.read_csv(out / "validation_metrics.csv", float_precision="round_trip")
    new_quality = pd.read_csv(out / "accepted_quality.csv", float_precision="round_trip")
    ref = pd.read_csv(out / "reference_metrics.csv", float_precision="round_trip")
    reference_metrics, reference_quality = references(out)
    metrics = pd.concat([reference_metrics, new_metrics], ignore_index=True, sort=False)
    quality = pd.concat([reference_quality, new_quality], ignore_index=True, sort=False)
    metric_keys = ["fold", "seed", "profile", "checkpoint_strategy", "kind"]
    quality_keys = metric_keys[:-1]
    if not new_metrics.profile.isin(NEW_PROFILES).all() or not new_quality.profile.isin(NEW_PROFILES).all():
        raise RuntimeError("Unexpected new profile in recorded outcomes.")
    if metrics.duplicated(metric_keys).any() or quality.duplicated(quality_keys).any():
        raise RuntimeError("Duplicate predictor or generation outcome.")
    expected_quality = {(fold, seed, profile, strategy) for fold in FOLDS for seed in SEEDS
                        for profile in PROFILES for strategy in STRATEGIES}
    actual_quality = set(quality[quality_keys].itertuples(index=False, name=None))
    if actual_quality != expected_quality:
        raise RuntimeError("Every planned generator outcome, including failures, must be recorded.")
    if not metrics.checkpoint_strategy.isin(STRATEGIES).all():
        raise RuntimeError("Unexpected checkpoint strategy.")
    if not metrics[metrics.checkpoint_strategy == "final"].checkpoint_epoch.eq(100).all():
        raise RuntimeError("Primary comparison must use fixed epoch 100.")
    if len(ref) != 54 or ref.duplicated(["fold", "seed", "role", "kind"]).any():
        raise RuntimeError("No-augmentation / capped-bootstrap reference cohort differs from plan.")
    if not set(ref.role.unique()) == {"no_augmentation", "bootstrap"}:
        raise RuntimeError("Unrecognized real-data baseline role.")
    actual = metrics.merge(quality[quality_keys + ["passed"]], on=quality_keys, validate="many_to_one")
    if len(actual) != len(metrics) or not (bools(actual.physics_passed) == bools(actual.passed)).all():
        raise RuntimeError("Predictor physical status differs from actual generated-set checks.")
    summary = aggregate(metrics, ["fold", "profile", "checkpoint_strategy", "kind"])
    summary.to_csv(out / "three_seed_prediction_summary.csv", index=False)
    base_summary = aggregate(ref, ["fold", "role", "kind"])
    base_summary.to_csv(out / "real_reference_three_seed_summary.csv", index=False)
    qsum = quality_summary(quality)
    qsum.to_csv(out / "physical_success_summary.csv", index=False)
    comparisons = []
    for (profile, strategy), group in metrics.groupby(["profile", "checkpoint_strategy"]):
        for role, name in [("no_augmentation", "vs_no_augmentation"), ("bootstrap", "vs_capped_real_bootstrap")]:
            base = ref[ref.role == role].copy()
            base["checkpoint_strategy"] = strategy
            base["profile"] = role
            comparisons.append(paired(group, base, name))
    for strategy in STRATEGIES:
        groups = {p: metrics[(metrics.profile == p) & (metrics.checkpoint_strategy == strategy)].copy() for p in PROFILES}
        comparisons += [paired(groups["class_only"], groups["baseline"], "class_only_vs_baseline"),
                        paired(groups["class_and_moments"], groups["class_only"], "class_and_moments_vs_class_only"),
                        paired(groups["class_and_moments"], groups["baseline"], "class_and_moments_vs_baseline")]
    pairs = pd.concat(comparisons, ignore_index=True, sort=False)
    pairs.to_csv(out / "paired_prediction_comparisons.csv", index=False)
    psum = summarize_pairs(pairs)
    psum.to_csv(out / "paired_three_seed_summary.csv", index=False)
    assessment = []
    for kind in KINDS:
        for profile in NEW_PROFILES:
            for strategy in STRATEGIES:
                g = psum[(psum.kind == kind) & (psum.profile == profile) & (psum.checkpoint_strategy == strategy)
                         & (psum.comparison == "vs_no_augmentation")]
                full = len(g) == 3 and set(g.fold) == set(FOLDS) and bool(g.all_three_paired.all())
                assessment.append(dict(kind=kind, profile=profile, checkpoint_strategy=strategy,
                    all_three_folds_complete=full, all_three_folds_physical=bool(full and g.all_three_physical.all()),
                    n_folds_whole_rmse_improved=int((g.relative_rmse_all_pct < 0).sum()) if len(g) else 0,
                    n_folds_pollution_rmse_improved=int((g.relative_rmse_pollution_pct < 0).sum()) if len(g) else 0,
                    all_folds_whole_improved=bool(full and (g.relative_rmse_all_pct < 0).all()),
                    all_folds_pollution_improved=bool(full and (g.relative_rmse_pollution_pct < 0).all()),
                    assessment_is_exploratory=True, reused_validation=True, independently_confirmed=False))
    pd.DataFrame(assessment).to_csv(out / "controlled_candidate_assessment.csv", index=False)
    # The incumbent has a different quota/selector pipeline and is context only.
    incumbent_path = out / "incumbent_inverse_R2_context.csv"
    incumbent_summary = pd.DataFrame()
    if incumbent_path.exists():
        incumbent = pd.read_csv(incumbent_path, float_precision="round_trip")
        if len(incumbent) != 54 or incumbent.duplicated(["fold", "seed", "kind", "checkpoint_strategy"]).any():
            raise RuntimeError("Incumbent context cohort differs from its frozen source.")
        incumbent_summary = aggregate(incumbent, ["fold", "checkpoint_strategy", "kind"])
        incumbent_summary.to_csv(out / "incumbent_inverse_R2_context_summary.csv", index=False)
    design_folder = ROOT / "outputs" / "class_consistency_design_20261013"
    feasibility_path = design_folder / "RI_class_moment_feasibility.csv"
    feasibility = pd.read_csv(feasibility_path, float_precision="round_trip") if feasibility_path.exists() else pd.DataFrame()
    make_figures(out, psum, qsum)
    new_fits = status.get("new_prediction_fits", int((~bools(new_metrics.fit_reused)).sum()))
    new_gans = status.get("new_gans", 18)
    lines = ["# 类别一致性与类内矩 GAN 改进实验结果", "",
        f"本轮完成 {new_gans} 次新 GAN 训练、{new_fits} 次新预测器拟合。使用上一轮完全匹配的 9 个 GAN 作为基准，固定第 100 轮是主比较，训练 A 选择是次诊断。36 个新增生成分支及18个参考分支包含所有失败；不完整三种子组不计算均值。", "",
        "本轮针对后期类别漂移与类内分布收缩：class_only 在原限额低重构 GAN 中加入类别一致性项；class_and_moments 在同一类别一致性配置中再加入类内矩项。DI/RI 软协方差系数固定 0.2，重构权重 2、原全局矩权重 5、扩充比例 5%、合成权重 0.25。每类合成配额不超过真实类样本数的3倍；物理范围、峰值硬上限和WS/DI/RI代数关系继续共享。", "",
        "类别一致性项系数固定100，使用请求AP类别与最佳其他类的相似度差的平方铰链罚。每个训练时段的正间隔第10百分位数的一半用于设定训练间隔，并按每类中心能达到的间隔的0.25倍设上限；不读取验证集。类内矩附加系数固定0.1，类均值误差按 max（全局真实标准差，1e−5）归一化，类标准差误差按 max（真实类标准差，0.1倍全局真实标准差，1e−5）归一化。仅对真实类样本数至少10、训练批次该类至少4个样本的类别计算，按这些类别的配额重新归一化加权，维度权重沿用PM25为0.5、其余共同分配0.5。真实目标方差使用ddof=0，合成批次方差使用n/(n−1)校正；取平方根后仍有有限批次标准差偏差。", "",
        "原基准、类别一致性、类别与类内矩三个配置使用同一数据划分、预处理、AP类别、随机种子、上下文长度和预测器参数。训练选模保持相同 A 探针分数（重构1＋全局矩5）及质量门槛，未把新增损失项加入选模分数；B探针仅审计，不回选。验证误差只用于报告结果。", "",
        "## 主比较：固定第100轮", "",
        "单位沿用数据集的 PM25 浓度单位。表中每个值仅代表完整三种子均值；未通过实际物理检查的完整组保留为诊断，候选资格见质量表。", "",
        "| 时段 | 模型 | 真实基线整体/污染日 RMSE | 原 GAN | ＋类别一致性 | ＋类别与类内矩 |", "|---|---|---:|---:|---:|---:|"]
    for fold in FOLDS:
        for kind in KINDS:
            base = base_summary[(base_summary.fold == fold) & (base_summary.kind == kind) & (base_summary.role == "no_augmentation")]
            def cell(group):
                if len(group) == 0:
                    return "缺失（0/3）"
                r = group.iloc[0]
                return f"{fmt(r.rmse_all_mean)}/{fmt(r.rmse_pollution_mean)}" if r.all_three_available else f"不计算均值（{int(r.n_available)}/3）"
            def base_cell(group):
                if len(group) == 0:
                    return "缺失"
                r = group.iloc[0]
                return f"{fmt(r.rmse_all_mean)}/{fmt(r.rmse_pollution_mean)}" if r.all_three_available else "不计算均值"
            cells = [cell(summary[(summary.fold == fold) & (summary.kind == kind) & (summary.profile == p)
                                  & (summary.checkpoint_strategy == "final")]) for p in PROFILES]
            lines.append(f"| {LABELS[fold]} | {kind.upper()} | {base_cell(base)} | " + " | ".join(cells) + " |")
    lines += ["", "## 新增损失的配对变化", "",
        "固定100轮中，类别一致性与原GAN的差异用于判断类别项的作用；类别与类内矩配置相对于类别一致性配置的差异用于判断类内矩项的增量作用。负值代表RMSE降低，只有完整三种子可配对时才显示均值。", "",
        "| 时段 | 模型 | 比较（固定100轮） | 配对种子 | 整体RMSE变化 | 污染日RMSE变化 | 两组全部物理通过 |", "|---|---|---|---:|---:|---:|---|"]
    names = {"class_only_vs_baseline": "＋类别 vs 原GAN", "class_and_moments_vs_class_only": "＋类内矩 vs 仅类别"}
    for fold in FOLDS:
        for kind in KINDS:
            for name, label in names.items():
                g = psum[(psum.fold == fold) & (psum.kind == kind) & (psum.checkpoint_strategy == "final") & (psum.comparison == name)]
                if len(g):
                    r = g.iloc[0]
                    whole = f"{fmt(r.relative_rmse_all_pct, 2)}%" if r.all_three_paired else "缺失"
                    pollution = f"{fmt(r.relative_rmse_pollution_pct, 2)}%" if r.all_three_paired else "缺失"
                    lines.append(f"| {LABELS[fold]} | {kind.upper()} | {label} | {int(r.n_paired)}/3 | {whole} | {pollution} | {'是' if r.both_arms_three_physical else '否'} |")
    lines += ["", "## 实际生成质量与选模结果", "",
        "| 时段 | 配置 | 检查点策略 | 有检查点 | 完成配额 | 全部物理通过 |", "|---|---|---|---:|---:|---:|"]
    for strategy in STRATEGIES:
        for fold in FOLDS:
            for profile in PROFILES:
                r = qsum[(qsum.fold == fold) & (qsum.profile == profile) & (qsum.checkpoint_strategy == strategy)].iloc[0]
                lines.append(f"| {LABELS[fold]} | {PROFILE_LABELS[profile]} | {'固定100轮' if strategy == 'final' else '训练A选择'} | {int(r.n_selected_checkpoint_available)}/3 | {int(r.n_quota_complete)}/3 | {int(r.n_passed)}/3 |")
    lines += ["", "以下延续前轮SVR诊断，同时给出同配额真实重采样参考；RF/HGB的完整结果保存在CSV中。训练选择比较还受公共质量门槛和选中的轮次影响，不能解释为纯新增损失效应。", "",
        "| 时段 | 配置 | 策略 | 预测种子 | 整体 RMSE | 污染日 RMSE | 全部物理通过 |", "|---|---|---|---:|---:|---:|---:|"]
    for fold in FOLDS:
        real = base_summary[(base_summary.fold == fold) & (base_summary.kind == "svr") & (base_summary.role == "bootstrap")].iloc[0]
        lines.append(f"| {LABELS[fold]} | 同配额真实重采样 | 参考 | {int(real.n_available)}/3 | {fmt(real.rmse_all_mean)} | {fmt(real.rmse_pollution_mean)} | — |")
        for strategy in STRATEGIES:
            for profile in PROFILES:
                g = summary[(summary.fold == fold) & (summary.profile == profile) & (summary.kind == "svr") & (summary.checkpoint_strategy == strategy)]
                q = qsum[(qsum.fold == fold) & (qsum.profile == profile) & (qsum.checkpoint_strategy == strategy)].iloc[0]
                if len(g):
                    r = g.iloc[0]
                    lines.append(f"| {LABELS[fold]} | {PROFILE_LABELS[profile]} | {'固定100轮' if strategy == 'final' else '训练A选择'} | {int(r.n_available)}/3 | {fmt(r.rmse_all_mean)} | {fmt(r.rmse_pollution_mean)} | {int(q.n_passed)}/3 |")
                else:
                    lines.append(f"| {LABELS[fold]} | {PROFILE_LABELS[profile]} | {'固定100轮' if strategy == 'final' else '训练A选择'} | 0/3 | 缺失 | 缺失 | {int(q.n_passed)}/3 |")
    if not incumbent_summary.empty:
        lines += ["", "前轮保留的原始逆频配额 R2＋SVR 仅作完整流程参考：它的配额、训练抽样分布和训练选择集合均与本轮不同，不用于归因类别或类内矩项。其三种子训练选择结果如下。", "",
            "| 时段 | 原始逆频R2参考整体RMSE | 污染日RMSE |", "|---|---:|---:|"]
        for fold in FOLDS:
            g = incumbent_summary[(incumbent_summary.fold == fold) & (incumbent_summary.kind == "svr")
                                  & (incumbent_summary.checkpoint_strategy == "training_selected")]
            if len(g):
                r = g.iloc[0]
                lines.append(f"| {LABELS[fold]} | {fmt(r.rmse_all_mean)} | {fmt(r.rmse_pollution_mean)} |")
    if not feasibility.empty:
        lines += ["", "## 全局RI先验与类内真实分布的张力", "",
            "训练集诊断按固定配额权重将 PM25–RI 总协方差分解为类间项和类内项。如果全部类别的真实均值、标准差都严格保持，Cauchy–Schwarz给出的协方差上界 U 为类间协方差加各类PM25与RI标准差乘积的配额加权和。U＜0足以排除同时满足‘所有类矩严格真实’与‘全局RI协方差非负’；U≥0仅表示这个二阶上界没有排除可行性。", "",
            "| 时段 | 严格保持全部类矩时协方差上界U | 未纳入类内罚的稀有类配额比例 |", "|---|---:|---:|"]
        for fold in FOLDS:
            g = feasibility[feasibility.fold == fold]
            if len(g):
                r = g.iloc[0]
                lines.append(f"| {LABELS[fold]} | {fmt(r.maximum_total_covariance_if_all_class_means_stds_exact)} | {fmt(r.excluded_rare_quota_share * 100, 2)}% |")
        lines += ["", "两段历史期的上界为负，说明原约定的全局RI方向与完全复现真实类矩存在结构性冲突。本轮类内项为软罚且排除了稀有类，因此上述界不能直接宣告本轮模型不可行；满足全局门槛可能伴随部分均值或方差偏移，稀有类偏移也必须单独观察。", "",
            f"[查看训练集可行性诊断]({(design_folder / 'RI类内矩可行性诊断.md').as_posix()})。这是统计代数边界，并非化学守恒证明。"]
    lines += ["", "配额完成、生成类别匹配或协方差方向通过，并不等于真实条件分布已恢复；新增类别项可能仅提高分配命中率，类内矩项也可能改变均值/方差而不改善预测。需要将这些质量变化与实际生成的类内分布、随机噪声响应及预测误差一起判断。训练探针的类覆盖不等于实际生成配额完成。", "",
        "选模使用25/30/35/40/60/80/100轮，前三个检查点包含20轮预训练，不能将第25轮描述为已完成80轮对抗训练。两个新增配置的三种子结果均保留；失败不被删除，也不会以其余种子的均值替代三种子结论。", "",
        "## 方法边界与复核文件", "",
        "新增类别一致性与类内矩损失属于交底书路线的实验扩展。全部时段原始B≥0.6，专利原文的扩充触发条件没有满足；强制GAN用于研究不平衡。MDA8作为RI中的O3代理，DI/RI全局协方差符号是统计先验，不等于逐日化学动力学或质量守恒。硬峰值上限使共享峰值软罚始终为零，本轮无法判断该软罚的贡献。", "",
        "三个验证时段已重复使用，当前结果用于诊断与筛选，不能宣称独立盲测或最终跨年泛化。当前任务是使用当日环境变量估计当日PM25，并非可直接部署的次日预报。最终数据的上游CTGAN拟合范围仍未知；本轮所有新增预处理和AP均按训练时段拟合。", "",
        "- protocol_before_training.json：训练前冻结配置及新增损失权重。",
        "- reference_gan_metrics.csv、reference_gan_quality.csv：上一轮完全匹配GAN的结果与失败记录。",
        "- reference_metrics.csv、real_reference_three_seed_summary.csv：真实基线和同配额真实重采样。",
        "- accepted_quality.csv、physical_success_summary.csv：实际生成检查和固定三种子分母。",
        "- three_seed_prediction_summary.csv、paired_three_seed_summary.csv：完整三种子均值与配对变化。",
        "- controlled_candidate_assessment.csv：逐冻结策略的跨时段条件，不据此重新训练或更改选模规则。",
        "- incumbent_inverse_R2_context.csv及汇总：前轮原始逆频配额候选的完整流程参考，不作为本轮纯因素消融。",
        "- 每个分支的训练损失、A/B探针、检查点、synthetic.csv、quota_completion.csv、预测CSV和预测器文件：可复核模型与数据。"]
    extra = [p for p in out.glob("*.csv") if any(token in p.name for token in ["fidelity", "noise", "drift"])]
    if extra:
        lines += ["", "独立生成诊断文件："] + [f"- {p.name}" for p in sorted(extra)]
    diagnostic_report = out / "train_only_diagnostics" / "类别一致性训练诊断报告.md"
    decision_report = ROOT / "本轮优化结果_类别与类内分布.md"
    integrity_record = out / "class_consistency_integrity_audit.json"
    saved_generator_index = out / "repaired_generator_candidate_index.json"
    links = []
    for title, path in [("查看固定训练C库、类内分布与稀有类RI偏移诊断", diagnostic_report),
                        ("查看模型保留决定及下一步改进重点", decision_report),
                        ("查看九个修复后生成器研究候选的保存索引", saved_generator_index),
                        ("查看独立结果复核记录", integrity_record)]:
        if path.exists():
            links.append(f"- [{title}]({path.as_posix()})")
    if links:
        lines += ["", "预测结果需与生成质量及分布偏移一起判断，模型保留与后续研究决定见以下记录：", ""] + links
    lines += ["", f"![固定末轮预测变化]({(out / 'figures' / 'fixed100_prediction_change.png').as_posix()})", "",
              f"![实际生成物理检查通过数]({(out / 'figures' / 'physical_success_counts.png').as_posix()})"]
    report_path = out / "类别一致性与类内矩实验报告.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump(out / "class_consistency_report_complete.json", dict(completed=True, report=str(report_path),
        new_gans=new_gans, new_prediction_fits=new_fits, new_prediction_rows=len(new_metrics),
        reference_gan_prediction_rows=len(reference_metrics), total_generation_outcomes=len(quality),
        primary="fixed_epoch100", expected_seeds_per_group=3, incomplete_means_suppressed=True,
        baseline_physical_failures_preserved=True, no_fitting=True, no_checkpoint_reselection=True,
        no_test_scoring=True, protocol_sha256_required_by_driver=True))
    print(str(report_path))
    print(psum[(psum.kind == "svr") & psum.comparison.isin(["class_only_vs_baseline", "class_and_moments_vs_class_only"])][
        ["comparison", "fold", "checkpoint_strategy", "n_paired", "n_physics_passed", "relative_rmse_all_pct", "relative_rmse_pollution_pct"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "class_consistency_20261013")
    args = parser.parse_args()
    report(args.output.resolve())


if __name__ == "__main__":
    main()
