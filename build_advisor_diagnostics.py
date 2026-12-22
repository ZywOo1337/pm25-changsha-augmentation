"""Build training-diagnostic figures 05--07 from frozen experiment CSVs.

No model fitting, checkpoint selection, or validation/test scoring occurs.
The plotted seed cohorts and units are explicit in the figures and sidecars.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DIAG = ROOT / "outputs" / "class_consistency_20261013" / "train_only_diagnostics"
OUT = ROOT / "outputs" / "advisor_figures_20261013"
FIGURES = OUT / "figures"
DATA = OUT / "source_data"
SEEDS = (42, 2026, 3407)
FOLDS = ("main", "historical_2020", "historical_2021")
FOLD_NAMES = ("主时间折", "历史 2020", "历史 2021")
COLORS = {"baseline": "#A0ADB8", "class_only": "#4D79B6",
          "class_and_moments": "#008C82", "incumbent": "#8A5AA5"}
INK = "#172B4D"
MUTED = "#5A6B7F"


def configure():
    for folder in (FIGURES, DATA):
        folder.mkdir(parents=True, exist_ok=True)
    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = [font_manager.FontProperties(fname=str(font)).get_name(), "DejaVu Sans"]
    plt.rcParams.update({"font.size": 16, "axes.titlesize": 20, "axes.labelsize": 17,
                         "xtick.labelsize": 16, "ytick.labelsize": 16,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#CBD5E1", "axes.unicode_minus": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42,
                         "savefig.facecolor": "white"})


def title(fig, headline, subtitle):
    fig.text(.055, .945, headline, fontsize=26, weight="bold", ha="left", va="top")
    fig.text(.055, .875, subtitle, fontsize=16, color=MUTED, ha="left", va="top")


def axes_style(ax, grid=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0, pad=9)
    if grid:
        ax.grid(axis="y", color="#E8EDF3", linewidth=1, zorder=0)
    ax.set_axisbelow(True)


def provenance(paths):
    return [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in paths]


def save(fig, name, frame, metadata):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(FIGURES / f"{name}.{suffix}", dpi=300)
    frame.to_csv(DATA / f"{name}.csv", index=False, encoding="utf-8-sig")
    metadata.update({"figure": name, "created_date": "2026-10-13", "size_inches": [16, 9],
                     "new_fit": False, "new_test_scoring": False,
                     "data_file": str((DATA / f"{name}.csv").resolve()),
                     "figure_files": [str((FIGURES / f"{name}.{s}").resolve())
                                      for s in ("png", "pdf", "svg")]})
    (DATA / f"{name}.metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    plt.close(fig)


def fig05():
    source = DIAG / "raw_probe_summary.csv"
    raw = pd.read_csv(source)
    profiles = ["baseline", "class_only", "class_and_moments"]
    frame = raw[(raw.fold == "main") & (raw.seed == 3407)
                & (raw.checkpoint_strategy == "final")].copy()
    frame = frame.set_index("profile").loc[profiles].reset_index()
    assert len(frame) == 3 and set(frame.checkpoint_epoch) == {100.0}
    assert set(frame.active_classes) == {36} and set(frame.draws_per_active_class) == {128}
    assert frame.pre_class_rejection.all()
    fig = plt.figure(figsize=(16, 9))
    title(fig, "类别一致性项修复了末轮类别漂移",
          "故障个例：主时间折 · 种子 3407 · 固定第 100 轮 · 原始 C 库，每类同一组 128 个输入")
    axs = fig.subplots(1, 3)
    fig.subplots_adjust(left=.065, right=.955, bottom=.28, top=.73, wspace=.34)
    labels = ["原配置", "+ 类别\n一致性", "+ 类别与\n类内矩"]
    colors = [COLORS[x] for x in profiles]
    panels = [("活跃类别覆盖", "covered_active_classes", (0, 42), "类别数"),
              ("配额加权匹配率", "matching_fraction_quota_weighted", (0, 1.17), "匹配率"),
              ("PM₂.₅ 均值漂移", "quota_weighted_pm_mean_shift", (0, 36), "生成 − 真实（μg/m³）")]
    for ax, (heading, field, limits, ylabel) in zip(axs, panels):
        vals = frame[field].to_numpy()
        ax.bar(np.arange(3), vals, width=.64, color=colors, zorder=3)
        ax.set_title(heading, pad=20, weight="bold")
        ax.set_ylim(*limits)
        ax.set_xticks(np.arange(3), labels)
        ax.set_ylabel(ylabel)
        if field == "matching_fraction_quota_weighted":
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        if field == "covered_active_classes":
            ax.set_yticks([0, 12, 24, 36])
        for x, v in enumerate(vals):
            text = (f"{int(v)}/36" if field == "covered_active_classes" else
                    f"{v:.2%}" if field == "matching_fraction_quota_weighted" else f"+{v:.2f}")
            ax.text(x, v + (limits[1] - limits[0]) * .035, text,
                    ha="center", fontsize=18, color=colors[x], weight="bold")
        axes_style(ax)
    fig.text(.055, .155, "修复类别覆盖与均值漂移；类内矩项进一步恢复分布宽度，但均值漂移存在权衡。",
             fontsize=19, weight="bold")
    fig.text(.055, .095, "此图为单个已披露失败种子的机制诊断，输出尚未经过类别拒绝筛选；不能代表三种子平均预测效果。",
             fontsize=14, color=MUTED)
    fig.text(.055, .035, "训练集诊断；未分析验证标签。", fontsize=13, color=MUTED)
    fig.text(.955, .035, "05 / 训练诊断", fontsize=13, color=MUTED, ha="right")
    save(fig, "Fig05_class_drift_repair", frame,
         {"sources": provenance([source]), "cohort": "main / seed 3407 / final epoch 100",
          "case_count": 1, "n_profiles": 3, "bank": "C_fixed_raw_probe",
          "draws_per_active_class": 128, "pre_class_rejection": True,
          "grouping": "No seed averaging. Exact shared-input single-case metrics.",
          "gates": "Raw finite output before class rejection; not final quota-accepted generation.",
          "interpretation": "Failure-case training mechanism, not prediction or chemical causality."})


def fig06():
    source = DIAG / "accepted_fidelity_summary.csv"
    raw = pd.read_csv(source)
    profiles = ("class_only", "class_and_moments")
    frame = raw[(raw.checkpoint_strategy == "final") & raw.profile.isin(profiles)].copy()
    assert len(frame) == 18 and frame.quota_complete.all()
    assert set(frame.seed) == set(SEEDS) and set(frame.checkpoint_epoch) == {100.0}
    counts = frame.groupby(["fold", "profile"]).within_pm_std_ratio.count()
    assert len(counts) == 6 and (counts == 3).all()
    fig = plt.figure(figsize=(16, 9))
    title(fig, "类内矩项扩大 PM₂.₅ 波动，但生成分布仍偏窄",
          "固定第 100 轮 · 完整接受集合 · 每个时间折、每种配置均为 3 个随机种子")
    ax = fig.add_axes([.075, .285, .855, .465])
    x = np.arange(3)
    width = .29
    for k, profile in enumerate(profiles):
        positions = x + (-.17 if k == 0 else .17)
        means = np.array([frame[(frame.fold == fold) & (frame.profile == profile)].within_pm_std_ratio.mean()
                          for fold in FOLDS])
        ax.bar(positions, means, width=width, color=COLORS[profile], alpha=.9, zorder=3)
        for i, fold in enumerate(FOLDS):
            rows = frame[(frame.fold == fold) & (frame.profile == profile)].set_index("seed").loc[list(SEEDS)]
            vals = rows.within_pm_std_ratio.to_numpy()
            jitter = np.array([-.055, 0, .055])
            ax.scatter(positions[i] + jitter, vals, s=55, color="white",
                       edgecolor=INK, linewidth=1.2, zorder=5)
            ax.text(positions[i], max(float(vals.max()), means[i]) + .028, f"{means[i]:.1%}",
                    ha="center", fontsize=19, color=COLORS[profile], weight="bold")
    ax.axhline(1, color=MUTED, ls=(0, (5, 4)), lw=1.6, zorder=2)
    ax.text(2.47, 1.035, "真实训练类内宽度 = 100%", ha="right", fontsize=16, color=MUTED)
    ax.set_xlim(-.6, 2.6)
    ax.set_ylim(0, 1.13)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("生成 / 真实：配额加权类内宽度比")
    ax.set_xticks(x, FOLD_NAMES)
    axes_style(ax)
    fig.legend(handles=[Patch(color=COLORS[profiles[0]], label="类别一致性"),
                        Patch(color=COLORS[profiles[1]], label="类别一致性 + 类内矩"),
                        plt.Line2D([], [], marker="o", color="none", markeredgecolor=INK,
                                   markerfacecolor="white", label="单个随机种子")],
               loc="upper left", bbox_to_anchor=(.075, .825), ncol=3, frameon=False, fontsize=14)
    fig.text(.055, .162, "类内波动由真实宽度的 16%–18%，提高至 41%–56%；仍需兼顾类均值漂移。",
             fontsize=19, weight="bold")
    fig.text(.055, .092, "宽度 = √(Σ 配额权重 × 类内人口方差)。有限配额影响观测方差；配额为 1 的类观测方差为 0。",
             fontsize=14, color=MUTED)
    fig.text(.055, .052, "仅 Ni ≥ 10 的类参与矩损失；低方差本身不足以证明模式坍塌。训练集诊断；未分析验证标签。",
             fontsize=13, color=MUTED)
    fig.text(.955, .035, "06 / 训练诊断", fontsize=13, color=MUTED, ha="right")
    save(fig, "Fig06_within_width", frame,
         {"sources": provenance([source]), "cohort": "3 folds × 2 profiles × 3 seeds / final epoch 100",
          "n_seeds_per_group": 3, "seed_ids": list(SEEDS), "baseline_omitted": True,
          "grouping": "Arithmetic three-seed means; each point is one seed; all 18 quota-complete.",
          "gates": "Final accepted generation after fixed quota and class rejection, upstream physics pass.",
          "ratio_definition": "sqrt(sum quota_weight * generated population variance within class) / sqrt(sum quota_weight * real population variance within class)",
          "finite_quota_note": "Denominator is real population class width, not the finite-quota bootstrap RMS.",
          "interpretation": "Training distribution width diagnosis, not validation/test improvement."})


def fig07():
    source = DIAG / "accepted_field_buckets.csv"
    bounds_source = DIAG / "real_quota_covariance_feasibility.csv"
    raw = pd.read_csv(source)
    frame = raw[(raw.profile == "class_and_moments") & (raw.checkpoint_strategy == "final")
                & (raw.bucket == "moment_excluded_N_lt_10")
                & raw.field.isin(["NO2", "MDA8", "RI_proxy"])].copy()
    assert len(frame) == 27 and frame.bucket_all_classes_represented.all()
    assert set(frame.seed) == set(SEEDS) and set(frame.checkpoint_epoch) == {100.0}
    counts = frame.groupby(["fold", "field"]).quota_weighted_mean_shift.count()
    assert len(counts) == 9 and (counts == 3).all()
    means = frame.groupby(["fold", "field"]).quota_weighted_mean_shift.mean().unstack()
    means = means.loc[list(FOLDS)]
    assert np.max(np.abs(means.NO2 + means.MDA8 - means.RI_proxy)) < 1e-7
    bounds = pd.read_csv(bounds_source)
    bounds = bounds[(bounds.bucket == "all") & (bounds.field == "RI_proxy")].set_index("fold").loc[list(FOLDS)]
    fig = plt.figure(figsize=(16, 9))
    title(fig, "稀疏类别出现 RI 偏移，仍需核查化学代理分布",
          "类别一致性 + 类内矩 · 固定第 100 轮 · Ni < 10 的类 · 每折 3 种子均值")
    ax = fig.add_axes([.075, .285, .475, .475])
    x = np.arange(3)
    no2 = means.NO2.to_numpy()
    mda8 = means.MDA8.to_numpy()
    ri = means.RI_proxy.to_numpy()
    ax.bar(x, np.maximum(no2, 0), width=.48, color=COLORS["class_only"], zorder=3)
    ax.bar(x, np.minimum(no2, 0), width=.48, color=COLORS["class_only"], zorder=3)
    ax.bar(x, mda8, bottom=np.maximum(no2, 0), width=.48,
           color=COLORS["class_and_moments"], zorder=3)
    ax.scatter(x, ri, marker="D", s=95, color=COLORS["incumbent"], edgecolor="white", linewidth=1.4, zorder=5)
    for i in range(3):
        ax.text(x[i] + .045, mda8[i] / 2 + max(no2[i], 0), f"+{mda8[i]:.2f}",
                ha="center", va="center", fontsize=17, color="white", weight="bold")
        ax.text(x[i], -3.1, f"NO₂ {no2[i]:+.2f}", ha="center", va="center",
                fontsize=16, color=COLORS["class_only"])
        ax.text(x[i], max(mda8[i] + max(no2[i], 0), ri[i]) + 1.5,
                f"RI {ri[i]:+.2f}", ha="center", fontsize=18,
                color=COLORS["incumbent"], weight="bold")
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlim(-.65, 2.65)
    ax.set_ylim(-4.5, 28)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_ylabel("稀疏类均值漂移（名义 μg/m³）")
    ax.set_xticks(x, FOLD_NAMES)
    axes_style(ax)
    fig.legend(handles=[Patch(color=COLORS["class_only"], label="NO₂ 分量"),
                        Patch(color=COLORS["class_and_moments"], label="MDA8 分量"),
                        plt.Line2D([], [], marker="D", color="none", markerfacecolor=COLORS["incumbent"],
                                   markeredgecolor="white", markersize=9, label="RI 净漂移")],
               loc="upper left", bbox_to_anchor=(.07, .825), ncol=3, frameon=False, fontsize=14)
    box = FancyBboxPatch((.625, .275), .32, .495, transform=fig.transFigure,
                         boxstyle="round,pad=.018,rounding_size=.015", facecolor="#F2F6FA", edgecolor="none")
    fig.add_artist(box)
    fig.text(.64, .74, "真实类统计与全局 RI 方向存在冲突", fontsize=18, weight="bold", va="top")
    fig.text(.64, .677, "精确保留各类真实均值和标准差时，\n配额加权 Cov(PM₂.₅, RI) 的上界：", fontsize=16, va="top", linespacing=1.6)
    v20 = bounds.loc["historical_2020", "exact_mean_std_covariance_upper_bound"]
    v21 = bounds.loc["historical_2021", "exact_mean_std_covariance_upper_bound"]
    fig.text(.64, .568, f"2020     {v20:,.2f}\n2021   {v21:,.2f}", fontsize=23,
             weight="bold", color=COLORS["incumbent"], va="top", linespacing=1.7)
    fig.text(.64, .445, "上界 < 0，而约束要求协方差 ≥ 0。\n因此无法同时精确满足这两项要求。\n界来自训练数据与 Cauchy–Schwarz；\n此处不是化学因果或守恒证明。", fontsize=16, va="top", linespacing=1.55)
    fig.text(.055, .168, "稀疏类 RI 正偏移主要来自 MDA8；方向检查通过，仍需审查分布真实性。",
             fontsize=19, weight="bold")
    fig.text(.055, .101, "RI = NO₂ + MDA8 为代理；单位沿用数据浓度量纲。漂移按稀疏桶内部配额归一加权，非全体样本均值。",
             fontsize=14, color=MUTED)
    fig.text(.055, .058, "Ni 为真实训练端点类样本数；协方差界量纲 (μg/m³)²。训练集诊断；未分析验证标签。",
             fontsize=13, color=MUTED)
    fig.text(.955, .035, "07 / 约束诊断", fontsize=13, color=MUTED, ha="right")
    frame = frame.merge(bounds[["exact_mean_std_covariance_upper_bound", "exact_means_std_requested_sign_impossible"]].reset_index(), on="fold", how="left")
    save(fig, "Fig07_sparse_RI_shift", frame,
         {"sources": provenance([source, bounds_source]),
          "cohort": "class_and_moments / 3 folds × 3 fields × 3 seeds / final epoch 100 / Ni < 10",
          "n_seeds_per_group": 3, "seed_ids": list(SEEDS),
          "grouping": "Three-seed means of shifts; class quota weights renormalized within Ni < 10 bucket.",
          "gates": "All sparse-bucket prescribed classes represented; final accepted generation.",
          "units": "Original concentration numerical units, nominal microgram/m^3; RI is NO2 + MDA8 proxy. Covariance bound units nominal (microgram/m^3)^2.",
          "negative_stack": "NO2 contribution below zero for historical_2020; RI diamond is signed NO2 + MDA8 total.",
          "bound_assumption": "Fix all active real class means and standard deviations under prescribed quota weights; Cauchy-Schwarz yields necessary covariance upper bound.",
          "interpretation": "Distribution and sign-constraint tension. No chemical causality or strict physical conservation claim."})


def captions():
    content = """# 训练与化学代理诊断图注

## Fig05：类别一致性项修复了末轮类别漂移

主时间折、种子 3407、第 100 轮的原始 C 库个例。每个活跃类使用同一组 128 个历史与噪声输入，输出尚未经过类别拒绝筛选。原配置覆盖 3/36 类，加入类别一致性后覆盖 36/36；配额加权匹配率为 18.64%、99.24%、95.91%，PM₂.₅ 配额加权均值漂移为 +30.58、+0.04、+3.38 μg/m³。三组从左至右为原配置、类别一致性、类别一致性 + 类内矩。该图展示一个已披露故障的训练机制，不能用作三种子平均预测改善证据。

## Fig06：类内矩项扩大波动，但接受后的生成分布仍偏窄

固定第 100 轮、类别拒绝筛选后完整配额接受集合；每折每配置恰有 3 个随机种子，圆点为单种子，柱为均值。类内宽度为配额加权人口方差之和的平方根，宽度比的分母为真实训练端点类内宽度。类别一致性配置三折均值为 15.6%、16.4%、17.7%；增加类内矩后为 41.0%、45.5%、55.8%。全部活跃类均参与图中统计，但仅 Ni ≥ 10 的类参与矩损失。有限配额会降低观测方差，配额为 1 的类观测方差必为 0；100% 参考线为真实人口宽度，不能解释为有限配额重采样的期望。原配置主折只完成 2/3 个末轮配额集合，故未将其不完整均值加入此图。

## Fig07：稀疏类别的 RI 偏移及约束张力

类别一致性 + 类内矩配置、第 100 轮、Ni < 10 稀疏类接受集合，恰有 3 个随机种子。均值漂移先按稀疏桶内部配额权重计算，再取三种子平均；单位沿用原数据浓度数值量纲，名义 μg/m³。RI = NO₂ + MDA8 为代理，橙色菱形为两分量有符号相加的净漂移；2020 的 NO₂ 分量为负，不能用无符号堆积替代。三折 RI 漂移分别为 +12.84、+18.36、+22.75，MDA8 分量为 +11.24、+19.65、+21.18。右侧必要界来自全部活跃类的真实训练均值、标准差及配额权重：如果它们精确不变，2020、2021 的整体 PM₂.₅–RI 协方差上界仍分别为 −17.50、−271.39 (μg/m³)²，因而不能同时达到非负协方差要求。此结果描述统计分布与约束的张力，没有证明化学因果关系，亦未分离各损失项的全部因果路径。

三图均从已完成实验 CSV 绘制；训练集诊断，未分析验证标签；没有新增模型拟合、验证/测试标签评分或检查点选择。PNG 为 300 dpi，PDF/SVG 为矢量版本，精确逐种子源数据及来源 SHA256 保存在同名 CSV 与 metadata.json。
"""
    (OUT / "figure_captions_diagnostics.md").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    configure()
    fig05()
    fig06()
    fig07()
    captions()
    print(json.dumps({"completed": True, "figures": ["Fig05_class_drift_repair", "Fig06_within_width", "Fig07_sparse_RI_shift"],
                      "output": str(OUT), "new_fit": False}, ensure_ascii=False))
