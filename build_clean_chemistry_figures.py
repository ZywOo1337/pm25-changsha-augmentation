"""Two chemistry/fidelity figures from saved summaries; no fitting or selection."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/natural_reference_20261014/three_seed_fidelity_summary.csv"
OUT = ROOT / "outputs/clean_figures_20261014/staging"
FOLDS = ["main", "historical_2020", "historical_2021"]
FOLD_LABELS = ["主折", "2020", "2021"]
PROFILES = ["original_direction_baseline", "natural_reference_ri", "natural_reference_ri_sparse_means"]
LABELS = ["原方向约束", "自然参考 RI", "自然参考 RI＋稀疏均值"]
COLORS = ["#4E79A7", "#86A0A6", "#3B8C6E"]
NAMES = ["03_稀疏类别化学偏移", "04_类内分布宽度"]


def setup_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 11,
        "ytick.labelsize": 10,
        "legend.fontsize": 11,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#8C9298",
        "axes.labelcolor": "#30373D",
        "xtick.color": "#30373D",
        "ytick.color": "#30373D",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def figure_data():
    df = pd.read_csv(SOURCE)
    chemistry = df.loc[
        df["checkpoint_strategy"].eq("final")
        & df["bucket"].eq("moment_excluded_N_lt_10")
        & df["field"].isin(["NO2", "MDA8", "RI_proxy"])
        & df["profile"].isin(PROFILES),
        ["fold", "profile", "checkpoint_strategy", "bucket", "field",
         "quota_weighted_absolute_class_mean_shift_mean",
         "quota_weighted_absolute_class_mean_shift_std",
         "quota_weighted_absolute_class_mean_shift_count"],
    ].copy()
    width = df.loc[
        df["checkpoint_strategy"].eq("final")
        & df["bucket"].eq("all")
        & df["field"].eq("PM25")
        & df["profile"].isin(PROFILES),
        ["fold", "profile", "checkpoint_strategy", "bucket", "field",
         "within_std_ratio_mean", "within_std_ratio_std", "within_std_ratio_count"],
    ].copy()
    for frame, count, expected in [
        (chemistry, "quota_weighted_absolute_class_mean_shift_count", 27),
        (width, "within_std_ratio_count", 9),
    ]:
        assert len(frame) == expected, (len(frame), expected)
        assert frame[count].eq(3).all(), "Only complete three-seed summaries are plotted."
        assert not frame.duplicated(["fold", "profile", "field"]).any()
        assert set(frame["fold"]) == set(FOLDS)
        assert set(frame["profile"]) == set(PROFILES)
        numeric = frame.select_dtypes(include=[np.number]).to_numpy()
        assert np.isfinite(numeric).all()
    return chemistry, width


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(.7)
    ax.spines["bottom"].set_linewidth(.7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E7E9EC", linewidth=.7)
    ax.tick_params(axis="both", length=3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))


def points(ax, frame, mean, sd):
    x = np.arange(3, dtype=float)
    handles = []
    for k, (profile, label, color) in enumerate(zip(PROFILES, LABELS, COLORS)):
        s = frame.loc[frame["profile"].eq(profile)].set_index("fold").loc[FOLDS]
        h = ax.errorbar(x + (k - 1) * .18, s[mean], yerr=s[sd],
                        fmt="o", markersize=6.5, color=color, markeredgewidth=0,
                        elinewidth=1.3, capsize=3.5, capthick=1.3, label=label)
        handles.append(h)
    ax.set_xticks(x, FOLD_LABELS)
    ax.set_xlim(-.50, 2.50)
    return handles


def build_figures():
    setup_style()
    chemistry, width = figure_data()
    fig1, axs = plt.subplots(1, 3, figsize=(12.8, 7.2))
    fig1.subplots_adjust(left=.075, right=.975, bottom=.16, top=.77, wspace=.29)
    handles = None
    for ax, field, title in zip(axs, ["NO2", "MDA8", "RI_proxy"], ["NO2", "MDA8", "RI"]):
        part = chemistry.loc[chemistry["field"].eq(field)]
        handles = points(ax, part,
                         "quota_weighted_absolute_class_mean_shift_mean",
                         "quota_weighted_absolute_class_mean_shift_std")
        clean_axes(ax)
        ax.set_title(title, pad=13)
        top = (part["quota_weighted_absolute_class_mean_shift_mean"]
               + part["quota_weighted_absolute_class_mean_shift_std"]).max()
        ax.set_ylim(0, top * 1.15)
    axs[0].set_ylabel("类均值绝对偏移（μg/m³）", labelpad=9)
    fig1.suptitle("稀疏类别化学偏移", fontsize=16, y=.94, fontweight="normal")
    fig1.legend(handles, LABELS, loc="upper center", bbox_to_anchor=(.5, .88),
                ncol=3, frameon=False, handletextpad=.6, columnspacing=2.2)
    fig1.text(.5, .060, "Ni < 10；RI = NO2 + MDA8；3次重复，误差线为标准差",
              ha="center", fontsize=10, color="#606970")

    fig2, ax = plt.subplots(figsize=(12.8, 7.2))
    fig2.subplots_adjust(left=.105, right=.955, bottom=.18, top=.77)
    handles = points(ax, width, "within_std_ratio_mean", "within_std_ratio_std")
    clean_axes(ax)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.axhline(1, color="#8D9398", linestyle=(0, (5, 4)), linewidth=1, zorder=1)
    ax.text(2.45, 1.025, "训练端点 = 1", ha="right", fontsize=10, color="#70777D")
    ax.set_ylabel("PM2.5 类内标准差比", labelpad=10)
    fig2.suptitle("类内分布宽度", fontsize=16, y=.94, fontweight="normal")
    fig2.legend(handles, LABELS, loc="upper center", bbox_to_anchor=(.5, .88),
                ncol=3, frameon=False, handletextpad=.6, columnspacing=2.2)
    fig2.text(.5, .064, "按配额汇总；生成/训练端点标准差；含有限配额影响",
              ha="center", fontsize=10, color="#606970")
    fig2.text(.5, .031, "3次重复，误差线为标准差", ha="center", fontsize=10, color="#606970")
    return list(zip(NAMES, [fig1, fig2]))


def export_data():
    OUT.mkdir(parents=True, exist_ok=True)
    chemistry, width = figure_data()
    chemistry.to_csv(OUT / (NAMES[0] + "_data.csv"), index=False, encoding="utf-8-sig")
    width.to_csv(OUT / (NAMES[1] + "_data.csv"), index=False, encoding="utf-8-sig")
    manifest = {
        "source": str(SOURCE),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "checkpoint_strategy": "final",
        "AP_feature_threshold": 0.3,
        "profiles": dict(zip(PROFILES, LABELS)),
        "folds": dict(zip(FOLDS, FOLD_LABELS)),
        "figure_data_rows": dict(zip(NAMES, [len(chemistry), len(width)])),
        "assertions": {"all_summary_counts_equal_3": True, "unique_fold_profile_field": True},
        "chemistry_statistic": "Quota-weighted absolute class mean shift; each field evaluated independently.",
        "width_statistic": "Quota-weighted within-class generated/training-endpoint PM25 standard deviation ratio; finite quotas retained.",
        "error_bars": "Standard deviation of three repeats; not confidence intervals.",
        "training": False,
        "fitting": False,
        "checkpoint_reselection": False,
    }
    (OUT / "chemistry_figure_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    export_data()
    for name, fig in build_figures():
        fig.savefig(OUT / (name + ".png"), dpi=300, facecolor="white")
        fig.savefig(OUT / (name + ".svg"), facecolor="white")
        plt.close(fig)
    print(json.dumps({"output": str(OUT), "figures": NAMES}, ensure_ascii=False))
