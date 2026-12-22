"""Report the frozen capped-quota / reconstruction-2 / covariance experiment.

No fitting, generation, checkpoint reselection, or test scoring occurs here.
Incomplete three-seed cohorts retain their individual rows but never receive
a three-seed mean. Fixed epoch 100 is the primary soft-loss comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Preserve the established sklearn/OpenMP import order on this Windows host.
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
STRATEGIES = ["final", "sparse_selected", "dense_selected"]
METRICS = ["rmse_all", "rmse_pollution", "mae", "bias_pollution", "score"]
LABELS = {"main": "主验证期", "historical_2020": "2020 前向期", "historical_2021": "2021 前向期"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bools(values):
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fmt(value, digits=3):
    return f"{float(value):.{digits}f}" if pd.notna(value) and np.isfinite(float(value)) else "缺失"


def complete(frame):
    return len(frame) == 3 and set(frame.seed.astype(int)) == SEEDS and not frame.seed.duplicated().any()


def aggregate(frame, keys):
    records = []
    for names, group in frame.groupby(keys, dropna=False, sort=True):
        if not isinstance(names, tuple):
            names = (names,)
        record = dict(zip(keys, names))
        full = complete(group)
        record.update(n_available=len(group), expected_seeds=3, all_three_available=full,
                      available_seeds=",".join(str(s) for s in sorted(group.seed.astype(int))))
        if "physics_passed" in group:
            record["n_physics_passed"] = int(bools(group.physics_passed).sum())
            record["all_three_physical"] = bool(full and record["n_physics_passed"] == 3)
        for metric in METRICS:
            if metric in group:
                vals = pd.to_numeric(group[metric], errors="coerce")
                valid = full and np.isfinite(vals.to_numpy()).all()
                record[f"{metric}_mean"] = float(vals.mean()) if valid else np.nan
                record[f"{metric}_std"] = float(vals.std(ddof=1)) if valid else np.nan
        records.append(record)
    return pd.DataFrame(records)


def pair(after, before, keys, name):
    paired = after.merge(before, on=keys, suffixes=("_after", "_before"), validate="one_to_one")
    rows = []
    for row in paired.to_dict("records"):
        r = {key: row[key] for key in keys}
        r["comparison"] = name
        for key in ["physics_weight", "checkpoint_strategy", "checkpoint_epoch", "physics_passed"]:
            if key not in r:
                r[key] = row.get(key + "_after", row.get(key))
        for metric in METRICS:
            a, b = row.get(metric + "_after"), row.get(metric + "_before")
            if a is not None and b is not None:
                r[metric + "_after"] = a
                r[metric + "_before"] = b
                r["delta_" + metric] = a - b
                r["relative_" + metric + "_pct"] = (a / b - 1) * 100 if b != 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def summarize_pairs(frame):
    keys = ["comparison", "fold", "kind", "physics_weight", "checkpoint_strategy"]
    rows = []
    if frame.empty:
        return pd.DataFrame()
    for names, group in frame.groupby(keys, dropna=False, sort=True):
        r = dict(zip(keys, names))
        full = complete(group)
        passed = int(bools(group.physics_passed).sum()) if "physics_passed" in group else 0
        r.update(n_paired=len(group), expected_seeds=3, all_three_paired=full,
                 n_physics_passed=passed, all_three_physical=bool(full and passed == 3),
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
            r["relative_" + metric + "_pct"] = float((va.mean() / vb.mean() - 1) * 100) if valid and vb.mean() != 0 else np.nan
            r["n_" + metric + "_improved"] = int((va < vb).sum())
        rows.append(r)
    return pd.DataFrame(rows)


def quality_summary(quality):
    rows = []
    for fold in FOLDS:
        for coefficient in [0., .2]:
            for strategy in STRATEGIES:
                g = quality[(quality.fold == fold) & np.isclose(quality.physics_weight, coefficient)
                            & (quality.checkpoint_strategy == strategy)]
                r = dict(fold=fold, physics_weight=coefficient, checkpoint_strategy=strategy,
                         n_outcomes=len(g), expected_seeds=3, all_three_recorded=complete(g),
                         available_seeds=",".join(str(s) for s in sorted(g.seed.astype(int))))
                for name in ["passed", "quota_complete", "finite", "selected_checkpoint_available", "domain_passed"]:
                    r["n_" + name] = int(bools(g[name]).sum()) if name in g else 0
                r["n_physics_failed"] = len(g) - r["n_passed"]
                r["n_positive_DI"] = int((pd.to_numeric(g.get("corr_pm_di", pd.Series(dtype=float)), errors="coerce") > 0).sum())
                r["n_negative_RI"] = int((pd.to_numeric(g.get("corr_pm_ri_proxy", pd.Series(dtype=float)), errors="coerce") < 0).sum())
                rows.append(r)
    return pd.DataFrame(rows)


def old_context():
    """Contextual R=10 controls are descriptive, with distinct selectors labelled."""
    prior = ROOT / "outputs" / "gan_checkpoint_reconstruction_20261013"
    full = ROOT / "outputs" / "full_environment_gan_20261013"
    dense = ROOT / "outputs" / "dense_early_checkpoint_20261013"
    a = pd.read_csv(prior / "validation_metrics.csv", float_precision="round_trip")
    a = a[(a.policy == "capped_inverse") & (a.role == "covariance_gan") & a.reconstruction_weight.eq(10.)].copy()
    a["reference_strategy"] = "R10_" + a.checkpoint_strategy
    a["source_batch"] = str(prior)
    b = pd.read_csv(full / "validation_metrics.csv", float_precision="round_trip")
    b = b[(b.fold != "main") & (b.policy == "capped_inverse") & (b.role == "covariance") & b.synthetic_weight.eq(.25)].copy()
    b["reference_strategy"] = "R10_final"
    b["source_batch"] = str(full)
    c = pd.read_csv(dense / "dense_selected_validation.csv", float_precision="round_trip")
    c["fold"] = "main"
    c["reference_strategy"] = "R10_dense_selected"
    c["source_batch"] = str(dense)
    return pd.concat([a, b, c], ignore_index=True, sort=False)


def make_figures(out, summary, qsum):
    available = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.sans-serif"] = [next((f for f in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"] if f in available), "DejaVu Sans")]
    plt.rcParams["axes.unicode_minus"] = False
    figures = out / "figures"; figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    x = np.arange(3)
    data = summary[(summary.comparison == "vs_no_augmentation") & (summary.checkpoint_strategy == "final")]
    for column, kind in enumerate(KINDS):
        for row, metric in enumerate(["rmse_all", "rmse_pollution"]):
            ax = axes[row, column]
            for coefficient, offset, color, label in [(0., -.18, "#9CAABA", "协方差权重 0"), (.2, .18, "#287B88", "协方差权重 0.2")]:
                vals, counts = [], []
                for fold in FOLDS:
                    d = data[(data.fold == fold) & (data.kind == kind) & np.isclose(data.physics_weight, coefficient)]
                    vals.append(float(d.iloc[0]["relative_" + metric + "_pct"]) if len(d) else np.nan)
                    counts.append(int(d.iloc[0].n_paired) if len(d) else 0)
                bars = ax.bar(x + offset, vals, width=.34, color=color, label=label)
                for bar, value, count in zip(bars, vals, counts):
                    if np.isfinite(value):
                        ax.annotate(f"{value:+.2f}%", (bar.get_x() + bar.get_width()/2, value), xytext=(0, 4 if value >= 0 else -12), textcoords="offset points", ha="center", fontsize=8)
                    else:
                        ax.text(bar.get_x() + .17, 0, f"缺 {3-count} 个种子", ha="center", va="bottom", fontsize=8)
            ax.axhline(0, color="#66717D", linewidth=.8)
            ax.set_xticks(x, ["主验证期", "2020", "2021"])
            ax.set_title(kind.upper() + ("：整体" if row == 0 else "：污染日"))
            ax.set_ylabel("相对真实数据基线 RMSE 变化（%）")
            ax.grid(axis="y", alpha=.18)
            lower, upper = ax.get_ylim()
            padding = (upper-lower)*.12
            ax.set_ylim(lower-padding, upper+padding)
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("固定第 100 轮：完整三种子均值；负值代表 RMSE 降低\n协方差方向未通过的组仅用于消融诊断，候选资格见质量表", fontsize=13)
    fig.savefig(figures / "fixed100_prediction_change.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    for ax, fold in zip(axes, FOLDS):
        for coefficient, offset, color in [(0., -.18, "#9CAABA"), (.2, .18, "#287B88")]:
            d = qsum[(qsum.fold == fold) & np.isclose(qsum.physics_weight, coefficient)].set_index("checkpoint_strategy")
            vals = [int(d.loc[s, "n_passed"]) for s in STRATEGIES]
            bars = ax.bar(np.arange(3) + offset, vals, width=.34, color=color, label=f"权重 {coefficient:g}")
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x()+.17, val+.08, f"{val}/3", ha="center", fontsize=10)
        ax.set_xticks(np.arange(3), ["末轮100", "稀疏选择", "早期加密"])
        ax.set_ylim(0, 3.6); ax.set_yticks([0, 1, 2, 3]); ax.set_title(LABELS[fold])
        ax.set_ylabel("完整配额且全部物理检查通过的种子数")
        ax.grid(axis="y", alpha=.18)
    axes[0].legend(fontsize=9)
    fig.suptitle("训练选择与真实生成质量分开记录：未合格和不完整分支保留在分母内")
    fig.savefig(figures / "physical_success_counts.png", dpi=170)
    plt.close(fig)


def report(out):
    status = read_json(out / "capped_recon2_physics_complete.json")
    if not status.get("completed"):
        raise RuntimeError("Report requires the completed frozen experiment.")
    protocol = read_json(out / "protocol_before_training.json")["protocol"]
    metrics = pd.read_csv(out / "validation_metrics.csv", float_precision="round_trip")
    quality = pd.read_csv(out / "accepted_quality.csv", float_precision="round_trip")
    ref = pd.read_csv(out / "reference_metrics.csv", float_precision="round_trip")
    old = pd.read_csv(out / "inverse_recon2_reference_metrics.csv", float_precision="round_trip")
    if metrics.duplicated(["fold", "seed", "physics_weight", "checkpoint_strategy", "kind"]).any():
        raise RuntimeError("Duplicate predictor outcome rows.")
    if quality.duplicated(["fold", "seed", "physics_weight", "checkpoint_strategy"]).any() or len(quality) != 54:
        raise RuntimeError("Every planned generator outcome, including failure, must be recorded.")
    if not metrics.checkpoint_strategy.isin(STRATEGIES).all():
        raise RuntimeError("Unexpected checkpoint strategies.")
    exact_ref = ["fold", "seed", "kind", "role"]
    if len(ref) != 54 or ref.duplicated(exact_ref).any() or len(old) != 54:
        raise RuntimeError("Frozen baseline/reference cohort differs from plan.")
    final = metrics[metrics.checkpoint_strategy == "final"].copy()
    if not final.checkpoint_epoch.eq(100).all():
        raise RuntimeError("Primary comparison must use epoch 100 without selection.")
    # Physics status must come from actual accepted generation, not probe A/B.
    actual = metrics.merge(quality[["fold", "seed", "physics_weight", "checkpoint_strategy", "passed"]],
                           on=["fold", "seed", "physics_weight", "checkpoint_strategy"], validate="many_to_one")
    if not (bools(actual.physics_passed) == bools(actual.passed)).all():
        raise RuntimeError("Predictor physical status differs from actual generated-set checks.")
    summary = aggregate(metrics, ["fold", "physics_weight", "checkpoint_strategy", "kind"])
    summary.to_csv(out / "three_seed_prediction_summary.csv", index=False)
    qsum = quality_summary(quality); qsum.to_csv(out / "physical_success_summary.csv", index=False)
    comparisons = []
    for (coefficient, strategy), group in metrics.groupby(["physics_weight", "checkpoint_strategy"]):
        for role, name in [("no_augmentation", "vs_no_augmentation"), ("bootstrap", "vs_capped_real_bootstrap")]:
            baseline = ref[ref.role == role].copy()
            comparisons.append(pair(group, baseline, ["fold", "seed", "kind"], name))
        old_strategy = "final" if strategy == "final" else "training_selected" if strategy == "sparse_selected" else None
        if coefficient == .2 and old_strategy is not None:
            source = old[old.checkpoint_strategy == old_strategy].copy()
            comparisons.append(pair(group, source, ["fold", "seed", "kind"], "capped_vs_original_inverse_R2"))
    for strategy in STRATEGIES:
        after = metrics[(metrics.checkpoint_strategy == strategy) & np.isclose(metrics.physics_weight, .2)].copy()
        before = metrics[(metrics.checkpoint_strategy == strategy) & np.isclose(metrics.physics_weight, 0.)].copy()
        comparisons.append(pair(after, before, ["fold", "seed", "kind"], "covariance_point2_vs_zero"))
    pairs = pd.concat(comparisons, ignore_index=True, sort=False)
    pairs.to_csv(out / "paired_prediction_comparisons.csv", index=False)
    psum = summarize_pairs(pairs); psum.to_csv(out / "paired_three_seed_summary.csv", index=False)
    old_controls = old_context()
    old_controls.to_csv(out / "older_capped_R10_context_metrics.csv", index=False)
    old_summary = aggregate(old_controls, ["fold", "reference_strategy", "kind"])
    old_summary.to_csv(out / "older_capped_R10_context_summary.csv", index=False)
    # Selection-bank audits are descriptive; bank B never reselects a checkpoint.
    probes = []
    for fold in FOLDS:
        for seed in sorted(SEEDS):
            for coefficient in [0., .2]:
                folder = out / f"fold_{fold}" / f"seed_{seed}" / "capped_inverse" / "recon_2" / f"physics_{coefficient:g}"
                choice = read_json(folder / "selection_choices.json")
                a = {r["epoch"]: r for r in read_json(folder / "probe_A_scores.json")}
                b = {r["epoch"]: r for r in read_json(folder / "probe_B_audit.json")}
                for strategy, epoch in choice["epochs"].items():
                    probes.append(dict(fold=fold, seed=seed, physics_weight=coefficient,
                        checkpoint_strategy=strategy, selected_epoch=epoch,
                        A_qualified=False if epoch is None else bool(a[epoch]["qualified"]),
                        B_qualified=False if epoch is None else bool(b[epoch]["qualified"]),
                        A_score=None if epoch is None else a[epoch].get("score"),
                        B_score=None if epoch is None else b[epoch].get("score")))
    pd.DataFrame(probes).to_csv(out / "selector_A_B_summary.csv", index=False)
    make_figures(out, psum, qsum)
    focus = psum[(psum.comparison == "vs_no_augmentation") & (psum.kind == "svr")
                 & (psum.checkpoint_strategy == "final") & np.isclose(psum.physics_weight, .2)]
    if len(focus) == 3 and focus.all_three_paired.all():
        n_whole = int((focus.relative_rmse_all_pct < 0).sum())
        n_poll = int((focus.relative_rmse_pollution_pct < 0).sum())
        n_phys = int(focus.all_three_physical.sum())
        outcome = (f"主比较中，固定第100轮的限额配额 GAN＋SVR 在 {n_whole}/3 个时段降低整体 RMSE，"
                   f"在 {n_poll}/3 个时段降低污染日 RMSE；其中 {n_phys}/3 个时段的全部三种子都通过实际生成物理检查。"
                   + ("仍不能把它称为全部时段整体改善。" if n_whole != 3 else "这一改善来自已重复使用的验证时段，仍需新数据独立检验。"))
    else:
        outcome = "固定第100轮的部分 SVR 分支未形成完整三种子配对，本轮不计算这些组的三种子改善均值；失败记录继续保留。"
    lines = ["# 限额配额、低重构权重与物理协方差实验结果", "", outcome, "",
        f"已完成 {status['new_gans']} 次 GAN 训练、{status['new_prediction_fits']} 次新预测器拟合、{status['prediction_copies']} 个相同检查点预测副本。54 个生成分支包括失败记录；副本不算独立实验。未评估旧测试期，原始 Excel 保持不变。", "",
        "本轮冻结了扩充比例 5%、合成样本权重 0.25、重构权重 2、矩损失权重 5，并比较 DI/RI 软协方差权重 0 与 0.2。每个 AP 类最多申请其真实类别样本数的 3 倍。全部分支共享非负性、RH/TCC 范围、WS/DI/RI 代数关系和训练最大 PM25 硬上限。", "",
        "固定第 100 轮是主消融比较；稀疏与加密检查点由同一训练探针 A 选择，B 仅审计。两组选择器都要求 DI/RI 方向，因此选择分支比较同时受可选检查点集合影响，不解释为纯协方差损失效应。", "",
        "## 主比较：固定第 100 轮", "",
        "以下只在同组完整三种子可配对时显示均值；物理方向未通过的完整组保留预测结果用于消融诊断。", "",
        "| 时段 | 模型 | 真实基线整体/污染日 RMSE | 限额 GAN λ=0 整体/污染日 | 限额 GAN λ=0.2 整体/污染日 | λ=0.2 完整且物理通过 |", "|---|---|---:|---:|---:|---:|"]
    for fold in FOLDS:
        for kind in KINDS:
            base = ref[(ref.fold == fold) & (ref.kind == kind) & (ref.role == "no_augmentation")]
            groups = [summary[(summary.fold == fold) & (summary.kind == kind) & np.isclose(summary.physics_weight, coefficient) & (summary.checkpoint_strategy == "final")] for coefficient in [0., .2]]
            def render(group):
                if len(group) == 0: return "缺失（0/3）"
                r = group.iloc[0]
                return f"{fmt(r.rmse_all_mean)}/{fmt(r.rmse_pollution_mean)}" if r.all_three_available else f"不计算三种子均值（{int(r.n_available)}/3）"
            physical = qsum[(qsum.fold == fold) & np.isclose(qsum.physics_weight, .2) & (qsum.checkpoint_strategy == "final")].iloc[0]
            lines.append(f"| {LABELS[fold]} | {kind.upper()} | {fmt(base.rmse_all.mean())}/{fmt(base.rmse_pollution.mean())} | {render(groups[0])} | {render(groups[1])} | {int(physical.n_passed)}/3 |")
    lines += ["", "## 三项配对判断", "", "| 时段 | 模型 | 比较（固定100轮） | 配对数 | 整体 RMSE 变化 | 污染日 RMSE 变化 |", "|---|---|---|---:|---:|---:|"]
    names = {"covariance_point2_vs_zero": "协方差0.2 vs 0", "capped_vs_original_inverse_R2": "限额 vs 原始逆频配额", "vs_capped_real_bootstrap": "GAN0.2 vs 同配额真实重采样"}
    selected = psum[(psum.checkpoint_strategy == "final") & np.isclose(psum.physics_weight, .2) & psum.comparison.isin(names)]
    for fold in FOLDS:
        for kind in KINDS:
            for name, label in names.items():
                g = selected[(selected.fold == fold) & (selected.kind == kind) & (selected.comparison == name)]
                if len(g):
                    r = g.iloc[0]
                    a = f"{fmt(r.relative_rmse_all_pct, 2)}%" if r.all_three_paired else "缺失"
                    b = f"{fmt(r.relative_rmse_pollution_pct, 2)}%" if r.all_three_paired else "缺失"
                    lines.append(f"| {LABELS[fold]} | {kind.upper()} | {label} | {int(r.n_paired)}/3 | {a} | {b} |")
    lines += ["", "负值表示 RMSE 降低。‘限额 vs 原始逆频配额’同时改变生成训练抽样分布和最终合成配额，是配额策略的综合效果。‘GAN vs 真实重采样’使用相同环境输入、历史训练终点、配额、扩充比例与样本权重；先前基线原样复用，未额外拟合。", "",
        "## 生成可用性与训练检查点", "", "| 时段 | 协方差权重 | 策略 | 有检查点 | 配额完成 | 全部物理通过 |", "|---|---:|---|---:|---:|---:|"]
    for r in qsum.to_dict("records"):
        lines.append(f"| {LABELS[r['fold']]} | {r['physics_weight']:g} | {r['checkpoint_strategy']} | {r['n_selected_checkpoint_available']}/3 | {r['n_quota_complete']}/3 | {r['n_passed']}/3 |")
    lines += ["", "SVR 的全部冻结策略列在下面。它延续前轮候选模型的诊断，策略均由训练探针提前决定；这张表不用于在验证集上挑选最佳策略。", "",
        "| 时段 | 协方差权重 | 策略 | 预测种子 | 整体 RMSE | 污染日 RMSE | 实际物理通过 |", "|---|---:|---|---:|---:|---:|---:|"]
    for fold in FOLDS:
        for coefficient in [0., .2]:
            for strategy in STRATEGIES:
                g = summary[(summary.fold == fold) & (summary.kind == "svr") & np.isclose(summary.physics_weight, coefficient) & (summary.checkpoint_strategy == strategy)]
                qs = qsum[(qsum.fold == fold) & np.isclose(qsum.physics_weight, coefficient) & (qsum.checkpoint_strategy == strategy)].iloc[0]
                if len(g):
                    r = g.iloc[0]
                    lines.append(f"| {LABELS[fold]} | {coefficient:g} | {strategy} | {int(r.n_available)}/3 | {fmt(r.rmse_all_mean)} | {fmt(r.rmse_pollution_mean)} | {int(qs.n_passed)}/3 |")
                else:
                    lines.append(f"| {LABELS[fold]} | {coefficient:g} | {strategy} | 0/3 | 缺失 | 缺失 | {int(qs.n_passed)}/3 |")
    lines += ["", "稀疏选择使用 40/60/80/100 轮；加密选择额外加入 25/30/35 轮。早期检查点包含 20 轮预训练，不能把第25轮称为完成了80轮对抗训练。训练探针的类覆盖不等于真实生成配额完成，实际生成检查决定候选资格。", "",
        "主比较与选择诊断各自保留全部计划种子。某分支不完整时，不删除失败种子后把其余种子均值写成三种子效果；所有可配对单种子变化保存在 paired_prediction_comparisons.csv。", "",
        "## 方法边界和可复核文件", "",
        "本轮仍是交底书路线的实验扩展。所有时段原始 B≥0.6，不满足专利原文扩充触发条件；强制 GAN 分支用于研究样本不平衡。MDA8 只作为 RI 中 O3 的代理，DI/RI 全局协方差符号是统计先验，不能视为逐日物理化学因果或质量守恒。两组共享峰值硬上限，因此峰值软罚始终为零；本轮不能证明该软罚的贡献。", "",
        "这三个验证时段已在前轮反复使用，结果用于优化和诊断，不能宣称独立盲测或最终跨年泛化。用户提供的最终数据上游 CTGAN 拟合范围仍未知；本轮对这份数据按时序重新拟合所有预处理和 AP。", "",
        "- protocol_before_training.json：训练前冻结配置。", "- reference_metrics.csv 与 reference_cohort_checks.json：真实基线及完全一致的训练预处理/配额检查。", "- inverse_recon2_reference_metrics.csv：原始逆频配额 R2 两种检查点参考。", "- accepted_quality.csv 与 physical_success_summary.csv：逐种子实际生成检查及固定三种子分母。", "- three_seed_prediction_summary.csv 与 paired_three_seed_summary.csv：完整三种子汇总及配对变化。", "- selector_A_B_summary.csv：训练 A 选择及 B 审计，B 不回选。", "- older_capped_R10_context_summary.csv：前轮 R10 参考；主时段稀疏方案失败的种子仍保留缺失。", "- 每个分支的 synthetic.csv、quota_completion.csv、predictions_<kind>.csv、predictor_<kind>.joblib 和 epoch_<轮次>.pt：可复现数据、预测和模型。", "",
        f"![固定末轮预测变化]({(out / 'figures' / 'fixed100_prediction_change.png').as_posix()})", "",
        f"![物理约束通过数]({(out / 'figures' / 'physical_success_counts.png').as_posix()})"]
    report_path = out / "限额配额与物理协方差实验报告.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dump(out / "quota_physics_report_complete.json", dict(completed=True, report=str(report_path),
        new_gans=status["new_gans"], new_prediction_fits=status["new_prediction_fits"],
        prediction_rows=len(metrics), generation_outcomes=len(quality), primary="fixed_epoch100",
        expected_seeds_per_group=3, incomplete_means_suppressed=True, no_fitting=True, no_test_scoring=True))
    print(str(report_path))
    print(psum[(psum.kind == "svr") & (psum.checkpoint_strategy == "final") & np.isclose(psum.physics_weight, .2)][["comparison", "fold", "n_paired", "n_physics_passed", "relative_rmse_all_pct", "relative_rmse_pollution_pct"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "capped_recon2_physics_20261013")
    args = parser.parse_args()
    report(args.output.resolve())


if __name__ == "__main__":
    main()
