"""Black-and-white four-panel figure following the published journal example.

Read archived summaries only. Importing and build_figures() do not write files.
"""
from pathlib import Path
import hashlib
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/natural_reference_20261014/three_seed_fidelity_summary.csv"
REFERENCE = ROOT / "outputs/journal_figures_20261014/reference_audit/hjkxxb-41-4-1565-9.jpg"
OUT = ROOT / "outputs/journal_figures_20261014/staging_published_style"
NAME = "Fig04_化学保真度与类内离散度"
FOLDS = ["main", "historical_2020", "historical_2021"]
FOLD_LABELS = ["主验证期", "2020", "2021"]
PROFILES = ["original_direction_baseline", "natural_reference_ri", "natural_reference_ri_sparse_means"]
LABELS = ["原方向约束", "自然 RI", "自然 RI＋稀疏均值"]
MARKERS = ["o", "s", "^"]
LINESTYLES = ["-", (0, (4, 2)), (0, (1, 2))]
MM = 1 / 25.4


def setup_style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "mathtext.fontset": "stix", "axes.unicode_minus": True,
        "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "axes.linewidth": .5, "lines.linewidth": .65,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.direction": "in", "ytick.direction": "in",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "black", "text.color": "black",
        "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
        "savefig.facecolor": "white",
    })


def figure_data():
    df = pd.read_csv(SOURCE)
    common = df["checkpoint_strategy"].eq("final") & df["profile"].isin(PROFILES)
    chemistry = df.loc[common & df["bucket"].eq("moment_excluded_N_lt_10")
                       & df["field"].isin(["NO2", "MDA8", "RI_proxy"]), [
        "fold", "profile", "checkpoint_strategy", "bucket", "field",
        "quota_weighted_absolute_class_mean_shift_mean",
        "quota_weighted_absolute_class_mean_shift_std",
        "quota_weighted_absolute_class_mean_shift_count",
    ]].copy()
    width = df.loc[common & df["bucket"].eq("all") & df["field"].eq("PM25"), [
        "fold", "profile", "checkpoint_strategy", "bucket", "field",
        "within_std_ratio_mean", "within_std_ratio_std", "within_std_ratio_count",
    ]].copy()
    for frame, count, n in [
        (chemistry, "quota_weighted_absolute_class_mean_shift_count", 27),
        (width, "within_std_ratio_count", 9),
    ]:
        assert len(frame) == n
        assert frame[count].eq(3).all()
        assert not frame.duplicated(["fold", "profile", "field"]).any()
        assert np.isfinite(frame.select_dtypes(include=[np.number])).all().all()
        assert set(frame["fold"]) == set(FOLDS)
    return chemistry, width


def error_curves(ax, frame, mean, std):
    handles = []
    for i, (profile, label, marker, style) in enumerate(zip(PROFILES, LABELS, MARKERS, LINESTYLES)):
        s = frame.loc[frame["profile"].eq(profile)].set_index("fold").loc[FOLDS]
        # Tiny categorical offsets expose coincident error bars without changing values.
        x = np.arange(3, dtype=float) + (i - 1) * .055
        h = ax.errorbar(x, s[mean].to_numpy(), yerr=s[std].to_numpy(),
                        marker=marker, linestyle=style, color="black", linewidth=.65,
                        markersize=3.0, markerfacecolor="white", markeredgecolor="black",
                        markeredgewidth=.5, elinewidth=.5, capsize=1.6, capthick=.5,
                        label=label, zorder=3)
        handles.append(h)
    ax.set_xticks(np.arange(3), FOLD_LABELS)
    ax.set_xlim(-.4, 2.4)
    return handles


def axes_style(ax, letter, variable):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(pad=2)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.text(.055, .96, f"{letter}.", transform=ax.transAxes,
            ha="left", va="top", fontsize=7, fontfamily="Times New Roman")
    ax.text(.965, .96, variable, transform=ax.transAxes, ha="right", va="top",
            fontsize=7, fontfamily="SimSun")


def build_figures():
    setup_style()
    chemistry, width = figure_data()
    fig, axs = plt.subplots(2, 2, figsize=(160 * MM, 140 * MM))
    # Axes 63.3 × 54.8 mm, width/height ≈ 1.15; margins and gaps follow the reference.
    fig.subplots_adjust(left=.095, right=.985, bottom=.085, top=.965,
                        wspace=.25, hspace=.25)
    for ax, field, letter, title in zip(axs.flat[:3], ["NO2", "MDA8", "RI_proxy"],
                                      ["a", "b", "c"],
                                      [r"$\mathrm{NO}_2$", r"$\mathrm{MDA8}$", r"$\mathrm{RI}$ 代理"]):
        sub = chemistry.loc[chemistry["field"].eq(field)]
        error_curves(ax, sub, "quota_weighted_absolute_class_mean_shift_mean",
                     "quota_weighted_absolute_class_mean_shift_std")
        axes_style(ax, letter, title)
        ax.set_ylabel(r"类均值绝对偏移/$(\mu\mathrm{g}\,\mathrm{m}^{-3})$",
                      fontfamily="SimSun", labelpad=3)
        lo = (sub["quota_weighted_absolute_class_mean_shift_mean"]
              - sub["quota_weighted_absolute_class_mean_shift_std"]).min()
        hi = (sub["quota_weighted_absolute_class_mean_shift_mean"]
              + sub["quota_weighted_absolute_class_mean_shift_std"]).max()
        upper = math.ceil(hi * 1.17 / 2) * 2
        lower = min(0, lo - .025 * upper)
        ax.set_ylim(lower, upper)
        # Show every complete mean ± SD interval, including the slightly negative
        # lower SD endpoint for sparse MDA8; do not truncate it at zero.
        assert lower <= lo and upper >= hi
    ax = axs[1, 1]
    handles = error_curves(ax, width, "within_std_ratio_mean", "within_std_ratio_std")
    axes_style(ax, "d", r"$\mathrm{PM}_{2.5}$")
    ax.set_ylabel("类内标准差 RMS 比", labelpad=3)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
    ax.axhline(1, color="black", linewidth=.5, linestyle=(0, (5, 3)), zorder=1)
    # Between the ratio=1 reference and the highest data error bars.
    legend_handles = [Line2D([], [], color="black", linewidth=.65, linestyle=style,
                             marker=marker, markersize=3, markerfacecolor="white",
                             markeredgewidth=.5) for style, marker in zip(LINESTYLES, MARKERS)]
    ax.legend(legend_handles, LABELS, loc="upper left", bbox_to_anchor=(.05, .82),
                       ncol=1, frameon=False, borderaxespad=0, labelspacing=.3,
                       handlelength=2.6, handletextpad=.6,
                       prop=FontProperties(family=["Times New Roman", "SimSun"], size=6.5))
    return [(NAME, fig)]


def export_data():
    OUT.mkdir(parents=True, exist_ok=True)
    chem, width = figure_data()
    chem.to_csv(OUT / (NAME + "_化学偏移.csv"), index=False, encoding="utf-8-sig")
    width.to_csv(OUT / (NAME + "_标准差RMS比.csv"), index=False, encoding="utf-8-sig")
    manifest = {
        "source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "published_reference_image": str(REFERENCE),
        "published_reference_sha256": hashlib.sha256(REFERENCE.read_bytes()).hexdigest(),
        "size_mm": [160, 140], "axes_mm": [63.2888888889, 54.7555555556],
        "axes_aspect_width_over_height": 1.1558441558,
        "fonts": {"Chinese": "SimSun", "Latin": "Times New Roman", "Math": "STIX", "size_pt": 7},
        "drawing": "black-and-white, inward ticks, 0.5 pt axes, 0.65 pt lines, hollow markers, no page-top legend or title",
        "AP_correlation_threshold": .30, "GAN_epoch": 100, "random_seed_count": 3,
        "error_bars": "complete mean ± sample SD (ddof=1), no confidence intervals",
        "chemistry_units": "μg/m³", "RMS_ratio_units": "dimensionless",
        "absolute_shift": "sum_sparse p_c * abs(mu_generated,c - mu_real,c), p_c normalized requested quotas within sparse Ni<10 classes; each field evaluated separately",
        "RI_proxy": "NO2 + MDA8",
        "RMS_ratio": "sqrt(sum_c p_c * sigma_generated,c^2) / sqrt(sum_c p_c * sigma_real,c^2)",
        "RMS_population_sd_ddof": 0, "RMS_finite_generation_quotas_retained": True,
        "RMS_is_mean_of_class_sd_ratios": False,
        "plot_rows": {"chemical_shift": len(chem), "RMS_ratio": len(width)},
        "no_training": True, "no_prediction_rescoring": True, "no_PDF_creation": True,
    }
    (OUT / "published_chemistry_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "published_chemistry_caption.md").write_text(
        "图4 不同RI约束方案的化学保真度与类内离散度。a—c为稀疏类别（真实训练端点数Ni<10）的配额加权类均值绝对偏移；NO₂、MDA8与RI代理分别计算，RI=NO₂+MDA8。d为PM₂.₅类内标准差RMS比：√(Σp_cσ²生成,c)/√(Σp_cσ²真实,c)，p_c为各正配额类别的归一化配额权重，σ为类内总体标准差（ddof=0）；虚线为1。所有方案的特征筛选阈值为0.30，采用第100轮生成器。点与误差线为3个随机种子的均值±标准差（ddof=1），完整显示误差范围。有限生成配额会影响标准差估计。\n",
        encoding="utf-8")
    return manifest


if __name__ == "__main__":
    export_data()
    for name, fig in build_figures():
        fig.savefig(OUT / (name + ".png"), dpi=600)
        fig.savefig(OUT / (name + ".svg"))
        plt.close(fig)
    print(json.dumps({"output": str(OUT), "figure": NAME}, ensure_ascii=False))
