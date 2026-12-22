"""Independent data and axis audit of Fig01/FigS1; no fitting or test scoring."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import build_journal_result_figures as target

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/journal_figures_20261014/figure_data"
SEEDS = (42, 2026, 3407)
FOLDS = ("main", "historical_2020", "historical_2021")
METRICS = ("rmse_all", "rmse_pollution", "bias_pollution")
sources = {}


def read(path):
    path = Path(path)
    sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pd.read_csv(path, float_precision="round_trip")


def frame_equal(left, right, keys, values, atol=1e-10):
    a = left.set_index(keys).sort_index()[values]
    b = right.set_index(keys).sort_index()[values]
    assert a.index.equals(b.index)
    diff = float(np.max(np.abs(a.to_numpy(dtype=float) - b.to_numpy(dtype=float))))
    assert diff < atol, diff
    return diff


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean = ROOT / "outputs/clean_figures_20261014/data_audit"
    summary = read(clean / "prediction_summary.csv")
    perseed = read(clean / "prediction_perseed.csv")
    reference = read(ROOT / "outputs/natural_reference_20261014/reference_metrics.csv")
    original = read(ROOT / "outputs/class_consistency_20261013/validation_metrics.csv")
    natural = read(ROOT / "outputs/natural_reference_20261014/validation_metrics.csv")
    base = reference.loc[reference.role.eq("no_augmentation")].copy()
    boot = reference.loc[reference.role.eq("bootstrap") & reference.policy.eq("capped_inverse") & reference.synthetic_weight.eq(.25)].copy()
    orig = original.loc[original.profile.eq("class_and_moments") & original.checkpoint_strategy.eq("final")].copy()
    assert len(base) == len(boot) == len(orig) == 27
    assert boot.n_generated.gt(0).all() and boot.role.eq("bootstrap").all()
    assert orig.role.eq("covariance_gan").all() and orig.checkpoint_epoch.eq(100).all()
    expected = []
    for frame, label in [(base, "real_only"), (boot, "bootstrap_0.30"), (orig, "original_direction_baseline")]:
        f = frame.copy()
        f["profile"] = label
        expected.append(f[["fold", "seed", "profile", "kind", "n", "n_pollution", *METRICS]])
    for profile in ["natural_reference_ri", "natural_reference_ri_sparse_means"]:
        f = natural.loc[natural.profile.eq(profile) & natural.checkpoint_strategy.eq("final")].copy()
        assert len(f) == 27 and f.checkpoint_epoch.eq(100).all()
        expected.append(f[["fold", "seed", "profile", "kind", "n", "n_pollution", *METRICS]])
    expected = pd.concat(expected, ignore_index=True)
    selected = summary.loc[summary.profile.isin(target.PROFILES)].copy()
    actual_seed = perseed.loc[perseed.profile.isin(target.PROFILES)].copy()
    max_seed_diff = frame_equal(actual_seed, expected, ["fold", "seed", "profile", "kind"], ["n", "n_pollution", *METRICS])
    keys = ["fold", "profile", "kind"]
    independent_summary = expected.groupby(keys, as_index=False).agg(
        seed_count=("seed", "nunique"),
        rmse_all_mean=("rmse_all", "mean"), rmse_all_std=("rmse_all", "std"),
        rmse_pollution_mean=("rmse_pollution", "mean"), rmse_pollution_std=("rmse_pollution", "std"),
        bias_pollution_mean=("bias_pollution", "mean"), bias_pollution_std=("bias_pollution", "std"))
    values = ["seed_count"] + [m+s for m in METRICS for s in ("_mean", "_std")]
    max_summary_diff = frame_equal(selected, independent_summary, keys, values)
    assert len(selected) == 45 and len(actual_seed) == 135
    assert selected.seed_count.eq(3).all()
    assert target.PROFILES == ["real_only", "bootstrap_0.30", "original_direction_baseline", "natural_reference_ri", "natural_reference_ri_sparse_means"]
    assert target.LABELS == ["未增强", "配额重采样", "原方向约束", "自然RI", "自然RI＋稀疏均值"]
    quotas01 = []
    for fold in FOLDS:
        plan_path = ROOT / f"outputs/full_environment_gan_20261013/fold_{fold}/quota_capped_inverse.json"
        sources[str(plan_path)] = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        quotas = np.array(plan["quotas"])
        assert boot.loc[boot.fold.eq(fold)].n_generated.eq(quotas.sum()).all()
        for seed in SEEDS:
            for branch, folder in [("original_direction_baseline", ROOT / f"outputs/class_consistency_20261013/fold_{fold}/seed_{seed}/class_and_moments/final"),
                                   ("natural_reference_ri", ROOT / f"outputs/natural_reference_20261014/fold_{fold}/seed_{seed}/natural_reference_ri/final"),
                                   ("natural_reference_ri_sparse_means", ROOT / f"outputs/natural_reference_20261014/fold_{fold}/seed_{seed}/natural_reference_ri_sparse_means/final")]:
                q = read(folder / "quota_completion.csv").sort_values("cluster")
                assert np.array_equal(q.requested.to_numpy(), quotas)
                assert np.array_equal(q.accepted.to_numpy(), quotas)
                quotas01.append({"fold": fold, "seed": seed, "profile": branch, "n_generated": int(quotas.sum()), "matches_saved_bootstrap_quota_plan": True})
    threshold_folder = ROOT / "outputs/correlation_threshold_gan_20261014"
    pairs = read(threshold_folder / "paired_fixed100_threshold_comparisons.csv")
    threshold = read(threshold_folder / "validation_metrics.csv")
    threshold = threshold.loc[threshold.checkpoint_strategy.eq("final")].copy()
    threshold_ref = read(threshold_folder / "reference_metrics.csv")
    threshold_boot = threshold_ref.loc[threshold_ref.role.eq("bootstrap")].copy()
    assert len(pairs) == len(threshold) == len(threshold_boot) == 27
    assert threshold.profile.eq("correlation_0.20").all()
    assert threshold.correlation_threshold.eq(.2).all()
    assert threshold.role.eq("covariance_gan").all() and threshold.checkpoint_epoch.eq(100).all()
    assert pairs.profile_before.eq("class_and_moments").all()
    assert pairs.profile_after.eq("correlation_0.20").all()
    for side, frame in [("before", orig), ("after", threshold)]:
        renamed = pairs.rename(columns={v+"_"+side: v for v in ["n", "n_pollution", "n_generated", *METRICS]})
        frame_equal(renamed, frame, ["fold", "seed", "kind"], ["n", "n_pollution", "n_generated", *METRICS])
    pair_boot = threshold.merge(threshold_boot, on=["fold", "seed", "kind"], suffixes=("_gan", "_boot"), validate="one_to_one")
    assert pair_boot.n_gan.eq(pair_boot.n_boot).all()
    assert pair_boot.n_pollution_gan.eq(pair_boot.n_pollution_boot).all()
    assert pair_boot.n_generated_gan.eq(pair_boot.n_generated_boot).all()
    quotaS1 = []
    for fold in FOLDS:
        for seed in SEEDS:
            ganq = read(threshold_folder / f"fold_{fold}/seed_{seed}/correlation_0.20/final/quota_completion.csv").sort_values("cluster")
            bootq = read(threshold_folder / f"fold_{fold}/seed_{seed}/bootstrap/weight_0.25/quota_completion.csv").sort_values("cluster")
            # GAN quota logs omit zero-quota classes; bootstrap logs retain them.
            # Compare on the union of class IDs after an explicit zero fill.
            union = sorted(set(ganq.cluster) | set(bootq.cluster))
            ga = ganq.set_index("cluster")[["requested", "accepted"]].reindex(union, fill_value=0)
            bo = bootq.set_index("cluster")[["requested", "accepted"]].reindex(union, fill_value=0)
            assert np.array_equal(ga, bo)
            assert np.array_equal(ganq.requested, ganq.accepted)
            quotaS1.append({"fold": fold, "seed": seed, "n_generated": int(ganq.accepted.sum()), "every_class_quota_equal": True,
                            "zero_quota_classes_omitted_from_gan_log": sorted(set(bootq.cluster) - set(ganq.cluster))})
    independent_changes = []
    for _, row in pairs.iterrows():
        for m in METRICS[:2]:
            delta = 100. * (row[m+"_after"] - row[m+"_before"]) / row[m+"_before"]
            assert abs(delta - row["delta_"+m+"_pct"]) < 1e-11
            independent_changes.append({"fold": row.fold, "seed": int(row.seed), "kind": row.kind, "metric": m,
                                        "comparison": "threshold_0.20_vs_0.30", "change_pct": delta})
    for _, row in pair_boot.iterrows():
        for m in METRICS[:2]:
            delta = 100. * (row[m+"_gan"] - row[m+"_boot"]) / row[m+"_boot"]
            independent_changes.append({"fold": row.fold, "seed": int(row.seed), "kind": row.kind, "metric": m,
                                        "comparison": "threshold_0.20_vs_matched_bootstrap", "change_pct": delta})
    independent_changes = pd.DataFrame(independent_changes)
    independent_paired_summary = independent_changes.groupby(["fold", "kind", "metric", "comparison"], as_index=False).change_pct.agg(mean="mean", std="std", count="count")
    scratch = ROOT / "outputs/journal_figures_20261014/staging/root_audit"
    scratch.mkdir(parents=True, exist_ok=True)
    target.DATA = scratch
    target.style()
    plotted_summary, _ = target.threshold_data()
    max_threshold_diff = frame_equal(plotted_summary, independent_paired_summary, ["fold", "kind", "metric", "comparison"], ["mean", "std", "count"])
    fig01 = target.fig_performance(summary)
    figS1 = target.fig_threshold(plotted_summary)
    axis_checks = {}
    for name, figure, dataset in [("Fig01", fig01, selected), ("FigS1", figS1, plotted_summary)]:
        per_row = []
        for row, metric in enumerate(METRICS[:2]):
            limits = [tuple(ax.get_ylim()) for ax in figure.axes[row*3:(row+1)*3]]
            assert len(set(limits)) == 1
            if name == "Fig01":
                low = float((dataset[metric+"_mean"] - dataset[metric+"_std"]).min())
                high = float((dataset[metric+"_mean"] + dataset[metric+"_std"]).max())
            else:
                s = dataset.loc[dataset.metric.eq(metric)]
                low = float((s["mean"] - s["std"]).min())
                high = float((s["mean"] + s["std"]).max())
                assert abs(limits[0][0] + limits[0][1]) < 1e-12
            assert limits[0][0] <= low and limits[0][1] >= high
            for col, ax in enumerate(figure.axes[row*3:(row+1)*3]):
                assert [t.get_text() for t in ax.get_xticklabels()] == ["RF", "HGB", "SVR"]
                assert target.FOLD_LABELS[col] in ax.get_title(loc="left")
            per_row.append({"metric": metric, "shared_y_limits": list(limits[0]), "data_mean_minus_sd_min": low,
                            "data_mean_plus_sd_max": high, "all_errorbars_within_axes": True})
        axis_checks[name] = per_row
        plt.close(figure)
    script = ROOT / "build_journal_result_figures.py"
    sources[str(script)] = hashlib.sha256(script.read_bytes()).hexdigest()
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in sources.items())
    audit = {"status": "passed", "reviewed_script": str(script), "source_files_sha256": sources,
             "all_sources_unchanged": True, "no_script_changes": True, "no_training": True,
             "no_test_scoring": True, "Fig01": {"selected_summary_rows": 45, "selected_seed_rows": 135,
                 "three_seeds_per_group": True, "source_metric_max_abs_difference": max_seed_diff,
                 "mean_sd_reproduction_max_abs_difference": max_summary_diff,
                 "bootstrap_role": "bootstrap", "bootstrap_policy": "capped_inverse", "synthetic_weight": .25,
                 "fixed_gan_epoch": 100, "label_order": list(zip(target.PROFILES, target.LABELS)),
                 "quota_checks": quotas01, "baseline_deterministic_fits_reused_not_independent_replicates": True},
             "FigS1": {"paired_gan_rows": 27, "paired_bootstrap_rows": 27, "per_seed_changes": 108,
                 "summary_groups": 36, "three_seeds_per_group": True,
                 "paired_summary_max_abs_difference": max_threshold_diff,
                 "percentage_computed_within_each_seed_before_summary": True,
                 "formula": "100*(RMSE_threshold0.20-RMSE_reference)/RMSE_reference",
                 "negative_values_favor_threshold0.20_gan": True,
                 "bootstrap_role": "bootstrap", "same_generated_count_and_each_class_quota": True,
                 "quota_checks": quotaS1,
                 "threshold_change_also_changes_clustering_and_quota_not_pure_single_loss_ablation": True},
             "axis_checks": axis_checks, "issues": []}
    path = OUT / "root_plot_independent_audit.json"
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "audit": str(path), "source_metric_max_difference": max_seed_diff,
                      "Fig01_summary_max_difference": max_summary_diff, "FigS1_summary_max_difference": max_threshold_diff}, ensure_ascii=False))


if __name__ == "__main__":
    main()
