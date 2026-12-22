"""Paper-sized prediction diagnostics from saved validation predictions only.

No estimator or generator is fitted or loaded.  ``build_figures`` returns open
Matplotlib figures for the parent writer; this module never writes a PDF.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "journal_figures_20261014"
STAGING = OUT / "staging"
DATA = OUT / "figure_data" / "prediction_diagnostics"
SEEDS = (42, 2026, 3407)
FOLDS = ("main", "historical_2020", "historical_2021")
FOLD_LABELS = {"main": "主验证期", "historical_2020": "2020验证期", "historical_2021": "2021验证期"}
PROFILES = ("baseline", "original_direction", "natural_reference_ri_sparse_means")
PROFILE_LABELS = {
    "baseline": "未增强",
    "original_direction": "原方向约束",
    "natural_reference_ri_sparse_means": "自然RI＋稀疏均值",
}
COLORS = {"baseline": "#666666", "original_direction": "#3B6D9A", "natural_reference_ri_sparse_means": "#3D8B75"}
MARKERS = {"baseline": "o", "original_direction": "s", "natural_reference_ri_sparse_means": "^"}
BIN_EDGES = np.array([-np.inf, 35., 75., 115., 150., np.inf])
BIN_LABELS = ("≤35", "(35,75]", "(75,115]", "(115,150]", ">150")
# Keep Chinese axis labels outside MathText, whose STIX font has no CJK glyphs.
# Latin/Greek and superscripts use Times New Roman; CJK uses SimSun fallback.
UNIT = "μg·m⁻³"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def style() -> None:
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8.0,
        "mathtext.fontset": "stix",
        "axes.linewidth": .6,
        "lines.linewidth": .75,
        "xtick.major.width": .6,
        "ytick.major.width": .6,
        "xtick.major.size": 2.7,
        "ytick.major.size": 2.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def metrics(frame: pd.DataFrame) -> dict:
    obs = frame.observed_pm25.to_numpy(dtype=np.float64)
    est = frame.predicted_pm25.to_numpy(dtype=np.float64)
    err = est - obs
    pollution = obs > 75.
    return {
        "n": len(frame), "n_pollution": int(pollution.sum()),
        "rmse_all": float(np.sqrt(np.mean(err**2))),
        "rmse_pollution": float(np.sqrt(np.mean(err[pollution]**2))),
        "mae": float(np.mean(np.abs(err))),
        "r2": float(1. - np.sum(err**2) / np.sum((obs - obs.mean())**2)),
        "bias_pollution": float(np.mean(err[pollution])),
    }


def load_predictions() -> tuple[dict, dict]:
    """Load saved CSVs, independently reproduce saved metrics and cohorts."""
    ref_path = ROOT / "outputs/natural_reference_20261014/reference_metrics.csv"
    old_path = ROOT / "outputs/class_consistency_20261013/validation_metrics.csv"
    new_path = ROOT / "outputs/natural_reference_20261014/validation_metrics.csv"
    ref = pd.read_csv(ref_path)
    old = pd.read_csv(old_path)
    new = pd.read_csv(new_path)
    all_frames, sources, checks, long_rows = {}, {}, [], []
    cohort_hashes = {}
    for fold in FOLDS:
        canonical = None
        for seed in SEEDS:
            for profile in PROFILES:
                kinds = ("hgb", "svr") if fold == "main" and seed == 42 else ("hgb",)
                for kind in kinds:
                    if profile == "baseline":
                        saved = ref.loc[(ref.fold == fold) & (ref.seed == seed) &
                                        (ref.role == "no_augmentation") & (ref.kind == kind)]
                        assert len(saved) == 1, (fold, seed, kind, "reference ambiguity")
                        batch = Path(saved.iloc[0].source_batch)
                        path = batch / f"fold_{fold}/seed_{seed}/none/no_augmentation/weight_0/predictions_{kind}.csv"
                    elif profile == "original_direction":
                        saved = old.loc[(old.fold == fold) & (old.seed == seed) &
                                        (old.profile == "class_and_moments") &
                                        (old.checkpoint_strategy == "final") & (old.kind == kind)]
                        path = ROOT / f"outputs/class_consistency_20261013/fold_{fold}/seed_{seed}/class_and_moments/final/predictions_{kind}.csv"
                    else:
                        saved = new.loc[(new.fold == fold) & (new.seed == seed) &
                                        (new.profile == profile) &
                                        (new.checkpoint_strategy == "final") & (new.kind == kind)]
                        path = ROOT / f"outputs/natural_reference_20261014/fold_{fold}/seed_{seed}/{profile}/final/predictions_{kind}.csv"
                    assert len(saved) == 1, (fold, seed, profile, kind, "metric ambiguity")
                    original_hash = sha256(path)
                    frame = pd.read_csv(path, float_precision="round_trip")
                    assert list(frame.columns) == ["date", "observed_pm25", "predicted_pm25"]
                    assert not frame.isna().any().any()
                    assert frame.date.is_unique and frame.date.is_monotonic_increasing
                    assert np.isfinite(frame[["observed_pm25", "predicted_pm25"]]).all().all()
                    cohort = frame[["date", "observed_pm25"]]
                    if canonical is None:
                        canonical = cohort.copy()
                        cohort_hashes[fold] = hashlib.sha256(cohort.to_csv(index=False).encode()).hexdigest()
                    pd.testing.assert_frame_equal(cohort, canonical, check_exact=True)
                    calculated = metrics(frame)
                    discrepancies = {name: abs(value - float(saved.iloc[0][name])) for name, value in calculated.items()}
                    assert max(discrepancies.values()) < 1e-10, (path, discrepancies)
                    assert sha256(path) == original_hash
                    key = (fold, seed, profile, kind)
                    all_frames[key] = frame
                    sources[str(path)] = original_hash
                    checks.append({"fold": fold, "seed": seed, "profile": profile, "kind": kind,
                                   "source": str(path), **calculated,
                                   "max_metric_abs_error": max(discrepancies.values())})
                    expanded = frame.copy()
                    expanded.insert(0, "kind", kind)
                    expanded.insert(0, "profile", profile)
                    expanded.insert(0, "seed", seed)
                    expanded.insert(0, "fold", fold)
                    long_rows.append(expanded)
    DATA.mkdir(parents=True, exist_ok=True)
    pd.concat(long_rows, ignore_index=True).to_csv(DATA / "validation_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(DATA / "saved_metric_reproduction.csv", index=False, encoding="utf-8-sig")
    for path in (ref_path, old_path, new_path):
        sources[str(path)] = sha256(path)
    audit = {
        "sources_sha256": sources,
        "observation_and_date_sha256_by_fold": cohort_hashes,
        "every_profile_seed_and_model_has_identical_dates_and_observations_within_fold": True,
        "n_prediction_files": len(all_frames),
        "max_metric_abs_error": max(c["max_metric_abs_error"] for c in checks),
        "scatter_seed": 42,
        "scatter_is_saved_single_seed_predictions_not_ensemble": True,
        "bin_summary_seeds": list(SEEDS),
        "bin_edges": ["-inf", 35, 75, 115, 150, "inf"],
        "bin_thresholds_are_fixed_analysis_intervals_not_claimed_regulatory_grades": True,
        "new_fits": 0, "old_test_scored": False,
        "cohorts": {f: {"n": len(all_frames[(f, 42, "baseline", "hgb")]),
                         "start": all_frames[(f, 42, "baseline", "hgb")].date.iloc[0],
                         "end": all_frames[(f, 42, "baseline", "hgb")].date.iloc[-1]} for f in FOLDS},
    }
    return all_frames, audit


def build_scatter(frames: dict) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(180 / 25.4, 123 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.985, bottom=.14, top=.88, wspace=.19, hspace=.27)
    lim = 250.
    lower = 0.
    for row, kind in enumerate(("hgb", "svr")):
        for col, profile in enumerate(PROFILES):
            frame = frames[("main", 42, profile, kind)]
            lim = max(lim, np.ceil(frame[["observed_pm25", "predicted_pm25"]].to_numpy().max() / 25.) * 25.)
            lower = min(lower, np.floor(frame[["observed_pm25", "predicted_pm25"]].to_numpy().min() / 5.) * 5.)
    summary = []
    for row, kind in enumerate(("hgb", "svr")):
        for col, profile in enumerate(PROFILES):
            ax = axes[row, col]
            frame = frames[("main", 42, profile, kind)]
            obs, est = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
            high = obs > 75.
            ax.scatter(obs[~high], est[~high], s=8, c="#668097", alpha=.48,
                       edgecolors="none", zorder=2, rasterized=False)
            ax.scatter(obs[high], est[high], s=14, facecolors="none", edgecolors="#BF733B",
                       linewidths=.6, alpha=.95, zorder=3, rasterized=False)
            ax.plot([lower, lim], [lower, lim], color="black", linestyle=(0, (4, 3)), linewidth=.7, zorder=1)
            ax.set(xlim=(lower, lim), ylim=(lower, lim), aspect="equal")
            ax.set_xticks(np.arange(0, lim + .1, 50))
            ax.set_yticks(np.arange(0, lim + .1, 50))
            ax.tick_params(top=True, right=True)
            letter = chr(ord("a") + row * 3 + col)
            ax.set_title(f"({letter}) {kind.upper()} · {PROFILE_LABELS[profile]}", loc="left", pad=4)
            m = metrics(frame)
            text = (f"$n$ = {m['n']}\n$R^2$ = {m['r2']:.3f}\n"
                    f"RMSE = {m['rmse_all']:.2f}\nMAE = {m['mae']:.2f}")
            ax.text(.045, .945, text, transform=ax.transAxes, ha="left", va="top", fontsize=7.6, linespacing=1.1)
            if col == 0:
                ax.set_ylabel("估计浓度 / " + UNIT, labelpad=3)
            if row == 1:
                ax.set_xlabel("观测浓度 / " + UNIT, labelpad=3)
            summary.append({"panel": letter, "kind": kind, "profile": profile, "seed": 42, **m})
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=3.8, color="#668097", markeredgewidth=0, label="观测值 ≤75"),
               Line2D([], [], linestyle="none", marker="o", markersize=4.2, markerfacecolor="none", color="#BF733B", markeredgewidth=.7, label="观测值 >75"),
               Line2D([], [], color="black", linestyle=(0, (4, 3)), linewidth=.7, label="1∶1线")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .988), ncol=3, frameon=False, handlelength=1.8, columnspacing=2.)
    pd.DataFrame(summary).to_csv(DATA / "Fig02_scatter_metrics.csv", index=False, encoding="utf-8-sig")
    return fig


def build_concentration_errors(frames: dict) -> plt.Figure:
    rows = []
    for fold in FOLDS:
        for seed in SEEDS:
            for profile in PROFILES:
                frame = frames[(fold, seed, profile, "hgb")]
                obs, est = frame.observed_pm25.to_numpy(), frame.predicted_pm25.to_numpy()
                binids = np.digitize(obs, BIN_EDGES[1:-1], right=True)
                for index, label in enumerate(BIN_LABELS):
                    mask = binids == index
                    e = est[mask] - obs[mask]
                    rows.append({"fold": fold, "seed": seed, "profile": profile, "kind": "hgb",
                                 "bin_index": index, "bin_label": label, "n": int(mask.sum()),
                                 "rmse": float(np.sqrt(np.mean(e**2))) if mask.any() else np.nan,
                                 "mean_bias": float(np.mean(e)) if mask.any() else np.nan})
    data = pd.DataFrame(rows)
    summary = data.groupby(["fold", "profile", "bin_index", "bin_label"], sort=False).agg(
        n=("n", "first"), n_seeds=("seed", "nunique"), rmse_mean=("rmse", "mean"),
        rmse_sd=("rmse", "std"), bias_mean=("mean_bias", "mean"), bias_sd=("mean_bias", "std")).reset_index()
    assert (summary.n_seeds == 3).all()
    data.to_csv(DATA / "Fig03_bin_metrics_by_seed.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(DATA / "Fig03_bin_metrics_mean_sd.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(2, 3, figsize=(180 / 25.4, 125 / 25.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=.092, right=.983, bottom=.205, top=.91, wspace=.19, hspace=.28)
    x = np.arange(5)
    offsets = (-.14, 0, .14)
    max_rmse = max(summary.rmse_mean + summary.rmse_sd)
    min_bias = min(summary.bias_mean - summary.bias_sd)
    max_bias = max(summary.bias_mean + summary.bias_sd)
    rmse_top = np.ceil(max_rmse / 25.) * 25.
    bias_lower = np.floor(min_bias / 25.) * 25.
    bias_upper = max(15., np.ceil(max_bias / 10.) * 10. + 5.)
    for col, fold in enumerate(FOLDS):
        counts = summary.loc[(summary.fold == fold) & (summary.profile == "baseline")].sort_values("bin_index").n.to_numpy()
        for row, measure in enumerate(("rmse", "bias")):
            ax = axes[row, col]
            ax.set_xlim(-.43, 4.43)
            ax.tick_params(top=True, right=True)
            if row == 0:
                ax.set_ylim(0, rmse_top * 1.03)
                ax.set_yticks(np.arange(0, rmse_top + .1, 25))
            else:
                ax.set_ylim(bias_lower, bias_upper)
                ax.set_yticks(np.arange(bias_lower, 1., 25))
                ax.axhline(0, linewidth=.6, color="#333333", linestyle=(0, (4, 3)))
            ax.set_xticks(x, BIN_LABELS)
            letter = chr(ord("a") + row * 3 + col)
            title = f"({letter}) {FOLD_LABELS[fold]}" if row == 0 else f"({letter})"
            ax.set_title(title, loc="left", pad=15 if row == 0 else 4)
            if row == 0:
                for xpos, n in zip(x, counts):
                    ax.text(xpos, 1.008, f"$n$={n}", transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=6.9)
            for offset, profile in zip(offsets, PROFILES):
                part = summary.loc[(summary.fold == fold) & (summary.profile == profile)].sort_values("bin_index")
                nonempty = part.n.to_numpy() > 0
                y = part[f"{measure}_mean"].to_numpy()
                sd = part[f"{measure}_sd"].to_numpy()
                if not nonempty.all():
                    # NaN creates a gap, so no line crosses an unobserved interval.
                    y[~nonempty] = np.nan
                    sd[~nonempty] = np.nan
                ax.errorbar(x + offset, y, yerr=sd, color=COLORS[profile], linewidth=.72,
                            marker=MARKERS[profile], markersize=3., markeredgewidth=.65,
                            markerfacecolor="white", capsize=1.7, capthick=.6, elinewidth=.6,
                            label=PROFILE_LABELS[profile], zorder=3)
            if col == 0:
                ax.set_ylabel(("RMSE / " if row == 0 else "平均偏差 / ") + UNIT, labelpad=4)
            if row == 1:
                plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
                ax.set_xlabel("观测浓度区间 / " + UNIT, labelpad=5)
    handles = [Line2D([], [], color=COLORS[p], marker=MARKERS[p], markersize=3.5,
                      markerfacecolor="white", markeredgewidth=.65, linewidth=.75,
                      label=PROFILE_LABELS[p]) for p in PROFILES]
    fig.legend(handles=handles, ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.54, .02),
               columnspacing=2.1, handlelength=2.)
    return fig


def build_figures() -> list[tuple[str, plt.Figure]]:
    style()
    frames, audit = load_predictions()
    scatter = build_scatter(frames)
    errors = build_concentration_errors(frames)
    audit["figure_names"] = ["Fig02_观测估计对照", "Fig03_浓度段误差"]
    audit["uncertainty_definition"] = "Across the three saved seed runs, arithmetic mean ± sample standard deviation (ddof=1); not a confidence interval."
    audit["scatter_common_axis_limit"] = [float(v) for v in scatter.axes[0].get_xlim()]
    audit["negative_bias_definition"] = "estimated PM25 minus observed PM25; negative denotes underestimation."
    (DATA / "prediction_diagnostics_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    return [("Fig02_观测估计对照", scatter), ("Fig03_浓度段误差", errors)]


if __name__ == "__main__":
    STAGING.mkdir(parents=True, exist_ok=True)
    for name, figure in build_figures():
        figure.savefig(STAGING / f"{name}.png", dpi=600)
        figure.savefig(STAGING / f"{name}.svg")
        plt.close(figure)
    print(json.dumps({"status": "complete", "staging": str(STAGING), "data": str(DATA), "pdf_written": False}, ensure_ascii=False))
