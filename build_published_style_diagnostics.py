"""Validation diagnostics laid out after three inspected published journal figures.

Uses previously audited figure-data CSVs; no new scoring, fitting, or PDF writing.
API: build_figures() -> [(name, matplotlib.figure.Figure), ...].
"""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/journal_figures_20261014"
OLD_DATA = BASE / "figure_data/prediction_diagnostics"
STAGING = BASE / "staging_published_style"
DATA = BASE / "figure_data/published_prediction_diagnostics"
REFERENCES = BASE / "reference_audit"
PROFILES = ("baseline", "original_direction", "natural_reference_ri_sparse_means")
LABELS = ("未增强", "原方向约束", "自然RI＋稀疏均值")
FOLDS = ("main", "historical_2020", "historical_2021")
LINESTYLES = ("-", "--", ":")
MARKERS = ("o", "s", "^")
UNIT = "μg·m⁻³"
BIN_LABELS = ("≤35", "(35,75]", "(75,115]", "(115,150]", ">150")
MM = 1. / 25.4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"], "font.size": 7.,
        "axes.labelsize": 7., "axes.titlesize": 7., "axes.linewidth": .5,
        "xtick.labelsize": 7., "ytick.labelsize": 7.,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "lines.linewidth": .65, "legend.fontsize": 7.,
        "legend.frameon": False, "mathtext.fontset": "stix",
        "axes.unicode_minus": True, "svg.fonttype": "path", "pdf.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })


def load_saved():
    files = [OLD_DATA / "validation_predictions.csv", OLD_DATA / "Fig02_scatter_metrics.csv",
             OLD_DATA / "Fig03_bin_metrics_mean_sd.csv", OLD_DATA / "prediction_diagnostics_audit.json"]
    hashes = {str(p): sha(p) for p in files}
    predictions = pd.read_csv(files[0], float_precision="round_trip")
    metrics = pd.read_csv(files[1], float_precision="round_trip")
    bin_summary = pd.read_csv(files[2], float_precision="round_trip")
    old_audit = json.loads(files[3].read_text(encoding="utf-8"))
    assert old_audit["scatter_seed"] == 42
    assert old_audit["old_test_scored"] is False and old_audit["new_fits"] == 0
    for path, source_hash in old_audit["sources_sha256"].items():
        assert sha(path) == source_hash, path
    selected = predictions.loc[predictions.fold.eq("main") & predictions.seed.eq(42) &
                               predictions.kind.isin(["hgb", "svr"]) & predictions.profile.isin(PROFILES)].copy()
    assert len(selected) == 549 * 6 and len(metrics) == 6
    canonical = None
    for kind in ("hgb", "svr"):
        for profile in PROFILES:
            f = selected.loc[selected.kind.eq(kind) & selected.profile.eq(profile)]
            assert len(f) == 549 and f.date.is_unique
            cohort = f[["date", "observed_pm25"]].reset_index(drop=True)
            if canonical is None:
                canonical = cohort
            else:
                pd.testing.assert_frame_equal(cohort, canonical, check_exact=True)
    assert bin_summary.n_seeds.eq(3).all()
    assert len(bin_summary) == 45
    for name in ("hjkxxb-41-4-1565-9.jpg", "hjkxxb-38-5-2090-4.jpg", "hjkxxb-38-5-2090-7.jpg"):
        hashes[str(REFERENCES / name)] = sha(REFERENCES / name)
    return selected, metrics, bin_summary, hashes


def open_axes(ax):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(direction="in", width=.5, length=2.5, pad=2)


def scatter_figure(kind, predictions, metrics):
    # Published reference Fig. 9: three plots on a 2×2 lattice, legend alone in d.
    fig, axes = plt.subplots(2, 2, figsize=(160*MM, 140*MM), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.98, bottom=.09, top=.975, wspace=.235, hspace=.245)
    real_axes = (axes[0, 0], axes[0, 1], axes[1, 0])
    for index, (ax, profile, label) in enumerate(zip(real_axes, PROFILES, LABELS)):
        f = predictions.loc[predictions.kind.eq(kind) & predictions.profile.eq(profile)]
        m = metrics.loc[metrics.kind.eq(kind) & metrics.profile.eq(profile)].iloc[0]
        obs, est = f.observed_pm25.to_numpy(), f.predicted_pm25.to_numpy()
        high = obs > 75.
        ax.scatter(obs[~high], est[~high], s=4., color="#B8B8B8", alpha=.72,
                   edgecolors="none", zorder=2)
        ax.scatter(obs[high], est[high], s=9., facecolors="none", edgecolors="black",
                   linewidths=.5, zorder=3)
        ax.plot([-5, 250], [-5, 250], color="black", lw=.65, linestyle=(0, (4, 3)), zorder=1)
        ax.set(xlim=(-5, 250), ylim=(-5, 250), aspect="equal")
        ax.set_xticks(np.arange(0, 251, 50))
        ax.set_yticks(np.arange(0, 251, 50))
        # Each panel keeps its own horizontal axis label, as in the reference.
        ax.tick_params(labelbottom=True, labelleft=True)
        open_axes(ax)
        ax.text(.045, .97, chr(97 + index)+".", transform=ax.transAxes, va="top", fontsize=7.)
        ax.text(.095, .88, f"$R^2$ = {m.r2:.3f}\nRMSE = {m.rmse_all:.2f}",
                transform=ax.transAxes, ha="left", va="top", fontsize=7., linespacing=1.15)
        ax.text(.96, .045, label, transform=ax.transAxes, ha="right", va="bottom", fontsize=7.)
        ax.set_xlabel("观测浓度/("+UNIT+")", labelpad=3)
        ax.set_ylabel("估计浓度/("+UNIT+")", labelpad=3)
    legend_ax = axes[1, 1]
    legend_ax.set_axis_off()
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="#B8B8B8",
                      markeredgewidth=0., markersize=3.2, color="#B8B8B8", label="观测值 ≤75 "+UNIT),
               Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", markeredgecolor="black",
                      markeredgewidth=.5, markersize=3.6, color="black", label="观测值 >75 "+UNIT),
               Line2D([], [], color="black", linestyle=(0, (4, 3)), linewidth=.65, label="1∶1线")]
    legend_ax.legend(handles=handles, loc="center", frameon=False, handlelength=2.2,
                     handletextpad=.7, borderpad=0, labelspacing=.6)
    assert all(tuple(ax.get_xlim()) == (-5., 250.) for ax in real_axes)
    assert all(f[["observed_pm25", "predicted_pm25"]].min().min() >= -5. for f in
               [predictions.loc[predictions.kind.eq(kind)]])
    assert predictions.loc[predictions.kind.eq(kind), ["observed_pm25", "predicted_pm25"]].max().max() <= 250.
    return fig


def concentration_figure(fold, summary):
    # Published reference Fig. 4: two broad horizontal panels stacked vertically.
    fig = plt.figure(figsize=(160*MM, 159*MM))
    # Keep both data panels near the ~2:1 axis-box ratio of the published figure.
    # The 7.2 mm inter-panel gap carries only the short interval x-label.
    axes = [fig.add_axes([.10, .55, .87, .435]),
            fig.add_axes([.10, .075, .87, .43])]
    x = np.arange(5)
    counts = summary.loc[summary.fold.eq(fold) & summary.profile.eq("baseline")].sort_values("bin_index").n.to_numpy()
    assert len(counts) == 5
    for row, measure in enumerate(("rmse", "bias")):
        ax = axes[row]
        open_axes(ax)
        ax.set_xlim(-.42, 4.42)
        ax.set_xticks(x, BIN_LABELS)
        ax.tick_params(labelbottom=True)
        ax.text(.025, .975, chr(97+row)+".", transform=ax.transAxes, ha="left", va="top", fontsize=7.)
        for profile, label, linestyle, marker in zip(PROFILES, LABELS, LINESTYLES, MARKERS):
            part = summary.loc[summary.fold.eq(fold) & summary.profile.eq(profile)].sort_values("bin_index")
            nonempty = part.n.to_numpy() > 0
            y = part[f"{measure}_mean"].to_numpy().copy()
            sd = part[f"{measure}_sd"].to_numpy().copy()
            y[~nonempty], sd[~nonempty] = np.nan, np.nan
            ax.errorbar(x, y, yerr=sd, color="black", linestyle=linestyle, lw=.65,
                        marker=marker, markersize=3.1, markerfacecolor="white", markeredgewidth=.5,
                        capsize=1.5, capthick=.5, elinewidth=.5, label=label, zorder=3)
        if row == 0:
            ax.set_ylim(0, 125.)
            ax.set_yticks(np.arange(0, 126, 25))
            ax.set_ylabel("RMSE/("+UNIT+")", labelpad=3)
            for position, count in zip(x, counts):
                ax.text(position, .93, f"$n$={count}", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=6.5)
            ax.legend(loc="upper left", bbox_to_anchor=(.035, .80), frameon=False,
                      handlelength=2.4, borderpad=0, labelspacing=.5, handletextpad=.55)
        else:
            ax.set_ylim(-125., 15.)
            ax.set_yticks(np.arange(-125, 1, 25))
            ax.axhline(0, color="black", lw=.5, linestyle=(0, (5, 3)), zorder=1)
            ax.set_ylabel("平均偏差/("+UNIT+")", labelpad=3)
        ax.set_xlabel("观测浓度区间/("+UNIT+")", labelpad=3)
    return fig


def build_figures():
    style()
    predictions, metrics, summary, hashes = load_saved()
    figures = [("Fig02_HGB观测估计", scatter_figure("hgb", predictions, metrics)),
               ("Fig03_SVR观测估计", scatter_figure("svr", predictions, metrics)),
               ("Fig04_主验证期浓度段误差", concentration_figure("main", summary)),
               ("FigS2_2020浓度段误差", concentration_figure("historical_2020", summary)),
               ("FigS3_2021浓度段误差", concentration_figure("historical_2021", summary))]
    DATA.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(DATA / "scatter_saved_predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(DATA / "scatter_saved_metrics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(DATA / "concentration_saved_mean_sd.csv", index=False, encoding="utf-8-sig")
    assert all(sha(p) == h for p, h in hashes.items())
    audit = {"status": "passed", "sources_sha256": hashes, "source_files_unchanged": True,
             "reference_images_inspected_before_drawing": True,
             "scatter_layout_reference": "hjkxxb-41-4-1565-9.jpg",
             "bin_layout_reference": "hjkxxb-38-5-2090-4.jpg",
             "scatter_layout": "2×2; upper-left, upper-right, lower-left plots; lower-right pure shared legend",
             "bin_layout": "2×1 vertically stacked rectangular panels",
             "font_size_pt": 7., "axis_linewidth_pt": .5, "data_linewidth_pt": .65,
             "fonts": ["SimSun", "Times New Roman", "STIX"], "monochrome": True,
             "scatter_seed": 42, "scatter_axis_limits": [-5, 250], "checkpoint": "fixed epoch 100",
             "bin_summary": "saved per-seed metrics, arithmetic mean ± sample SD (ddof=1), not CI",
             "new_scoring": False, "new_training": False, "old_test_scored": False,
             "original_figure_scripts_preserved": True,
             "figures": [{"name": n, "width_mm": f.get_figwidth()/MM, "height_mm": f.get_figheight()/MM}
                         for n, f in figures]}
    (DATA / "published_style_diagnostics_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return figures


if __name__ == "__main__":
    STAGING.mkdir(parents=True, exist_ok=True)
    for name, figure in build_figures():
        figure.savefig(STAGING / (name+".png"), dpi=600)
        figure.savefig(STAGING / (name+".svg"))
        plt.close(figure)
    print(json.dumps({"status": "complete", "staging": str(STAGING), "figures": 5, "pdf_written": False}, ensure_ascii=False))
