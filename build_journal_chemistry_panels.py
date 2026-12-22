"""Journal-size chemistry and constraint panels from archived experimental data.

No training, rescoring, reselection, or PDF creation. Importing performs no writes.
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/journal_figures_20261014/staging"
FIDELITY = ROOT / "outputs/natural_reference_20261014/three_seed_fidelity_summary.csv"
QUALIFICATION = ROOT / "outputs/clean_figures_20261014/data_audit/qualification_summary.csv"
THRESHOLDS = ROOT / "outputs/correlation_threshold_sensitivity_20261014/threshold_sensitivity_summary.csv"
FOLDS = ["main", "historical_2020", "historical_2021"]
FOLD_LABELS = ["主验证期", "2020验证期", "2021验证期"]
PROFILES = ["original_direction_baseline", "natural_reference_ri", "natural_reference_ri_sparse_means"]
PROFILE_LABELS = ["原方向约束", "自然 RI", "自然 RI＋稀疏均值"]
COLORS = ["#3B6D9A", "#8DA6A7", "#3D8B75"]
MARKERS = ["s", "v", "^"]
NAMES = ["Fig04_化学保真度与类内离散度", "Fig05_约束资格与配额协方差上界"]
MM = 1 / 25.4


def setup_style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": .6,
        "lines.linewidth": .7,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#252525",
        "text.color": "#202020",
        "axes.labelcolor": "#202020",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
        "savefig.facecolor": "white",
    })


def figure_data():
    src = pd.read_csv(FIDELITY)
    common = src["checkpoint_strategy"].eq("final") & src["profile"].isin(PROFILES)
    chem = src.loc[common & src["bucket"].eq("moment_excluded_N_lt_10")
                   & src["field"].isin(["NO2", "MDA8", "RI_proxy"]), [
        "fold", "profile", "checkpoint_strategy", "bucket", "field",
        "quota_weighted_absolute_class_mean_shift_mean",
        "quota_weighted_absolute_class_mean_shift_std",
        "quota_weighted_absolute_class_mean_shift_count",
    ]].copy()
    width = src.loc[common & src["bucket"].eq("all") & src["field"].eq("PM25"), [
        "fold", "profile", "checkpoint_strategy", "bucket", "field",
        "within_std_ratio_mean", "within_std_ratio_std", "within_std_ratio_count",
    ]].copy()
    for frame, count, expected in [
        (chem, "quota_weighted_absolute_class_mean_shift_count", 27),
        (width, "within_std_ratio_count", 9),
    ]:
        assert len(frame) == expected
        assert frame[count].eq(3).all()
        assert not frame.duplicated(["fold", "profile", "field"]).any()
        assert set(frame["fold"]) == set(FOLDS)
        assert set(frame["profile"]) == set(PROFILES)
        assert np.isfinite(frame.select_dtypes(include=[np.number])).all().all()

    q = pd.read_csv(QUALIFICATION).set_index("profile").loc[PROFILES + ["threshold_0.20"]].reset_index()
    assert q["generation_count"].eq(9).all()
    assert q["quota_complete_count"].eq(9).all()
    assert q["original_constraint_count"].tolist() == [9, 5, 2, 9]
    assert q["reference_constraint_applicable_count"].tolist() == [0, 9, 9, 0]
    assert q["reference_constraint_count"].tolist() == [0, 9, 9, 0]
    threshold = pd.read_csv(THRESHOLDS)
    threshold = threshold.loc[threshold["correlation_threshold"].isin([.30, .25, .20]), [
        "fold", "correlation_threshold", "quota_exact_class_moments_U",
        "quota_total", "n_clusters", "zero_quota_classes",
        "quota_upper_bound_negative", "selected_features",
    ]].copy()
    assert len(threshold) == 9
    assert not threshold.duplicated(["fold", "correlation_threshold"]).any()
    assert np.isfinite(threshold["quota_exact_class_moments_U"]).all()
    assert threshold["quota_upper_bound_negative"].eq(threshold["quota_exact_class_moments_U"].lt(0)).all()
    return chem, width, q, threshold


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(pad=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))


def error_points(ax, frame, mean, sd):
    handles = []
    for i, (profile, label, color, marker) in enumerate(zip(PROFILES, PROFILE_LABELS, COLORS, MARKERS)):
        s = frame.loc[frame["profile"].eq(profile)].set_index("fold").loc[FOLDS]
        h = ax.errorbar(np.arange(3) + (i - 1) * .17, s[mean], yerr=s[sd],
                        fmt=marker, markersize=4.1, color=color,
                        markeredgecolor="white", markeredgewidth=.35,
                        elinewidth=.65, capsize=2, capthick=.65, label=label,
                        zorder=3)
        handles.append(h)
    ax.set_xticks(np.arange(3), FOLD_LABELS)
    ax.set_xlim(-.5, 2.5)
    return handles


def build_figures():
    setup_style()
    chemistry, width, qualification, threshold = figure_data()
    fig4, axs = plt.subplots(2, 2, figsize=(180 * MM, 125 * MM))
    fig4.subplots_adjust(left=.105, right=.985, bottom=.085, top=.865, hspace=.39, wspace=.31)
    handles = None
    for ax, field, letter, title in zip(axs.flat[:3], ["NO2", "MDA8", "RI_proxy"], ["a", "b", "c"],
                                      [r"$\mathrm{NO}_2$", r"$\mathrm{O}_3\mathrm{\ (MDA8)}$", r"$\mathrm{RI}$ 代理"]):
        part = chemistry.loc[chemistry["field"].eq(field)]
        handles = error_points(ax, part, "quota_weighted_absolute_class_mean_shift_mean",
                               "quota_weighted_absolute_class_mean_shift_std")
        clean_axes(ax)
        ax.set_title(r"$\mathrm{(" + letter + r")}$  " + title, loc="left", pad=7, fontfamily="SimSun")
        ax.set_ylabel(r"类均值绝对偏移/$(\mu\mathrm{g}\,\mathrm{m}^{-3})$", labelpad=4, fontfamily="SimSun")
        ymax = (part["quota_weighted_absolute_class_mean_shift_mean"]
                + part["quota_weighted_absolute_class_mean_shift_std"]).max()
        lower = (part["quota_weighted_absolute_class_mean_shift_mean"]
                 - part["quota_weighted_absolute_class_mean_shift_std"]).min()
        bottom = min(0, lower - .015*ymax) if lower < 0 else 0
        ax.set_ylim(bottom, ymax * 1.13)
    ax = axs[1, 1]
    error_points(ax, width, "within_std_ratio_mean", "within_std_ratio_std")
    clean_axes(ax)
    ax.set_title(r"$\mathrm{(d)}$  $\mathrm{PM}_{2.5}$ 类内离散度", loc="left", pad=7, fontfamily="SimSun")
    ax.set_ylabel("类内标准差比", labelpad=4)
    ax.set_ylim(0, 1.10)
    ax.set_yticks(np.arange(0, 1.01, .25))
    ax.axhline(1, color="#7D7D7D", linestyle=(0, (4, 3)), linewidth=.65, zorder=1)
    fig4.legend(handles, PROFILE_LABELS, loc="upper center", bbox_to_anchor=(.53, .985),
                ncol=3, frameon=False, handletextpad=.35, columnspacing=1.8,
                borderaxespad=0, handlelength=1.5)

    fig5 = plt.figure(figsize=(180 * MM, 100 * MM))
    axq = fig5.add_axes([.145, .225, .345, .675])
    axu = fig5.add_axes([.645, .225, .335, .675])
    qlabels = ["原方向约束", "自然 RI", "自然 RI＋均值", "阈值 0.20"]
    barheight = .27
    for i, row in qualification.iterrows():
        ypos = 3 - i
        n = int(row["generation_count"])
        original = int(row["original_constraint_count"])
        axq.barh(ypos + .16, original / n * 100, height=barheight,
                 color=COLORS[0], edgecolor="none", zorder=2)
        text_x = original / n * 100 - 2.6 if original >= 5 else original / n * 100 + 2.4
        axq.text(text_x, ypos + .16, f"{original}/{n}", va="center",
                 ha="right" if original >= 5 else "left", fontsize=8,
                 color="white" if original >= 5 else "#202020")
        if row["reference_constraint_applicable_count"]:
            count = int(row["reference_constraint_count"])
            axq.barh(ypos - .16, count / n * 100, height=barheight,
                     color=COLORS[2], edgecolor="none", zorder=2)
            axq.text(count / n * 100 - 2.6, ypos - .16, f"{count}/{n}", va="center",
                     ha="right", fontsize=8, color="white")
        else:
            axq.add_patch(Rectangle((45, ypos - .16 - barheight / 2), 10, barheight,
                                    facecolor="#F3F3F3", edgecolor="#A5A5A5", hatch="////", linewidth=.5))
            axq.text(61, ypos - .16, "—", va="center", ha="left", fontsize=8, color="#777777")
    clean_axes(axq)
    axq.set_title("(a)", loc="left", pad=7)
    axq.set_yticks(np.arange(3, -1, -1), qlabels)
    axq.set_xlim(0, 104)
    axq.set_xticks([0, 50, 100])
    axq.set_ylim(-.6, 3.6)
    axq.set_xlabel("约束通过率/%", labelpad=5)
    qhandles = [Patch(facecolor=COLORS[0], label="原门槛"),
                Patch(facecolor=COLORS[2], label="自然门槛"),
                Patch(facecolor="#F3F3F3", edgecolor="#A5A5A5", hatch="////", label="不适用")]
    axq.legend(handles=qhandles, loc="upper center", bbox_to_anchor=(.45, -.23),
               ncol=3, frameon=False, fontsize=7.5, handlelength=1.0,
               handletextpad=.35, columnspacing=.8)

    threshcolors = ["#3B6D9A", "#8B969D", "#C08A64"]
    hatches = ["", "//", ".."]
    x = np.arange(3)
    for i, (r, color, hatch) in enumerate(zip([.30, .25, .20], threshcolors, hatches)):
        s = threshold.loc[np.isclose(threshold["correlation_threshold"], r)].set_index("fold").loc[FOLDS]
        y = s["quota_exact_class_moments_U"].to_numpy()
        positions = x + (i - 1) * .235
        axu.bar(positions, y, width=.21, color=color, edgecolor="#FFFFFF", linewidth=.35,
                hatch=hatch, label=f"{r:.2f}", zorder=2)
        if np.isclose(r, .30):
            for px, val in zip(positions, y):
                if val < 0:
                    axu.text(px, val - 8, f"{val:.1f}".replace("-", "−"),
                             ha="center", va="top", fontsize=7, color="#333333")
    clean_axes(axu)
    axu.set_title("(b)", loc="left", pad=7)
    axu.set_xticks(x, FOLD_LABELS)
    axu.set_xlim(-.6, 2.6)
    axu.set_ylim(-320, 160)
    axu.set_yticks([-300, -200, -100, 0, 100])
    axu.set_ylabel(r"协方差上界 $U$/$(\mu\mathrm{g}\,\mathrm{m}^{-3})^{2}$", labelpad=3, fontfamily="SimSun")
    axu.axhline(0, color="#4F4F4F", linewidth=.65, zorder=3)
    axu.legend(title=r"筛选阈值 $|r|$", title_fontproperties=FontProperties(family="SimSun", size=8), loc="upper center",
               bbox_to_anchor=(.5, -.18), ncol=3, frameon=False,
               handlelength=1.1, handletextpad=.35, columnspacing=.9)
    return list(zip(NAMES, [fig4, fig5]))


def export_data():
    OUT.mkdir(parents=True, exist_ok=True)
    chem, width, q, threshold = figure_data()
    chem.to_csv(OUT / (NAMES[0] + "_化学偏移.csv"), index=False, encoding="utf-8-sig")
    width.to_csv(OUT / (NAMES[0] + "_标准差比.csv"), index=False, encoding="utf-8-sig")
    q = q.copy()
    # Preserve source counts, and explicitly distinguish NA from numerical zero.
    q["original_constraint_fraction"] = q["original_constraint_count"] / q["generation_count"]
    q["natural_reference_fraction"] = np.where(q["reference_constraint_applicable_count"].gt(0),
                                              q["reference_constraint_count"] / q["generation_count"], np.nan)
    q.to_csv(OUT / (NAMES[1] + "_约束资格.csv"), index=False, encoding="utf-8-sig")
    threshold.to_csv(OUT / (NAMES[1] + "_协方差上界.csv"), index=False, encoding="utf-8-sig")
    manifest = {
        "sources": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in [FIDELITY, QUALIFICATION, THRESHOLDS]],
        "figures": NAMES,
        "fold_labels": dict(zip(FOLDS, FOLD_LABELS)),
        "profile_labels": dict(zip(PROFILES, PROFILE_LABELS)),
        "sizes_mm": [[180, 125], [180, 100]],
        "checkpoint": "fixed epoch 100 (final)",
        "chemistry_AP_threshold": .30,
        "error_bars": "mean ± sample SD over 3 GAN seeds; not confidence intervals",
        "chemistry_mean_shift_units": "μg/m³",
        "covariance_U_units": "(μg/m³)²",
        "width_ratio_units": "dimensionless",
        "chemistry_definition": "Quota-weighted absolute within-class synthetic-versus-real endpoint mean difference, classes with real endpoint Ni < 10; NO2, MDA8, RI computed separately.",
        "RI_proxy": "NO2 + MDA8; the disclosure's O3 aggregation is unspecified",
        "width_definition": "Ratio of quota-weighted within-class standard-deviation RMS: sqrt(sum(p_c * sd_gen,c^2)) / sqrt(sum(p_c * sd_real,c^2)); p_c=q_c/sum(q_c), all positive-quota classes, finite quotas retained",
        "U_definition": "Maximum possible quota-distribution PM25–RI covariance if all real per-class means and standard deviations are exactly preserved: between-class covariance + sum(p_c * sd_PM,c * sd_RI,c)",
        "U_interpretation": "U < 0 proves incompatibility with covariance >= 0 under exact preserved moments; U >= 0 alone does not establish full feasibility",
        "qualification_counts": q.to_dict(orient="records"),
        "natural_reference_NA_profiles": ["original_direction_baseline", "threshold_0.20"],
        "zero_quota_note": "Both historical folds have 3 zero-quota AP classes at thresholds 0.20 and 0.25. Completion only means requested positive quotas.",
        "new_training": False, "new_prediction_scoring": False, "new_test_evaluation": False,
    }
    # Avoid non-standard NaN tokens in JSON.
    for row in manifest["qualification_counts"]:
        if not np.isfinite(row["natural_reference_fraction"]):
            row["natural_reference_fraction"] = None
    (OUT / "chemistry_journal_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    captions = """图4 不同RI约束方案的化学保真度与类内离散度。(a) NO₂、(b) O₃-MDA8及(c) RI代理在稀疏类别中的配额加权类均值绝对偏移；稀疏类别按真实训练端点数 Ni<10 定义，各变量分别计算绝对偏移，RI=NO₂+MDA8。(d) 各正配额类别的PM₂.₅生成/真实训练端点类内标准差比，经配额加权汇总；虚线为1。点和误差线分别为3个GAN随机种子的均值与标准差，采用第100轮生成器。特征筛选阈值为0.30。有限生成配额会影响类内标准差估计。\n\n图5 RI约束资格与配额分布下的类内矩可行性。(a) 第100轮生成结果在原RI门槛与自然参考RI门槛下的通过率，数字为通过数/总数；每个方案共9次生成（三折×三随机种子）。灰色斜线和破折号表示自然参考门槛不适用于该方案，并非通过率为0。(b) 在三个特征筛选阈值下，固定真实类别均值和标准差时，配额分布的PM₂.₅–RI协方差上界U。U<0说明精确保留所有类内矩与要求配额总体协方差≥0存在冲突；U≥0仅表示该上界未排除可行性。0.20和0.25阈值下，2020和2021验证期各有3个AP类别为零配额，因此配额完成不等于所有AP类别均有生成样本。\n"""
    captions = captions.replace("各正配额类别的PM₂.₅生成/真实训练端点类内标准差比，经配额加权汇总", "各正配额类别的PM₂.₅生成/真实训练端点类内标准差均方根之比，定义为 sqrt(Σp_c σ²_gen,c)/sqrt(Σp_c σ²_real,c)，其中p_c=q_c/Σq_c")
    captions = captions.replace("各变量分别计算绝对偏移，RI=NO₂+MDA8", "各变量分别计算Σq_c|μ_gen,c−μ_real,c|/Σq_c（在稀疏类中求和），RI=NO₂+MDA8；RI的绝对偏移并非NO₂和MDA8绝对偏移之和")
    captions = captions.replace("(b) 在三个特征筛选阈值下", "原门槛按生成配额分布计算RI方向，自然参考门槛按训练端点类别频率重加权（单行权重∝N_c/q_c）计算RI方向；两者仍检查DI、配额、类别和值域等共同门槛。(b) 在三个特征筛选阈值下")
    (OUT / "chemistry_journal_captions.md").write_text(captions, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    export_data()
    for name, fig in build_figures():
        fig.savefig(OUT / (name + ".png"), dpi=600, facecolor="white")
        fig.savefig(OUT / (name + ".svg"), facecolor="white")
        plt.close(fig)
    print(json.dumps({"output": str(OUT), "figures": NAMES}, ensure_ascii=False))
