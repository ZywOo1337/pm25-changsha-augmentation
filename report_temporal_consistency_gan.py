"""Read-only report of the frozen temporal GAN comparison.

Run only after experiment_complete.json. Missing predictions after the original
generation gate fails remain missing. No fitting, model loading, coefficient
selection, seed selection, new test evaluation, or PDF export occurs here.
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
import report_high_concentration_optimization as style_reference


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/temporal_consistency_gan_20261014"
REPORT = OUT / "report"
FIGURES = REPORT / "figures"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
GEN_ARMS = ("parent_epoch100", "continuation_control", "temporal_0p1", "temporal_1")
ARMS = (*GEN_ARMS, "training_selected", "bootstrap")
PREDICTORS = ("history26_guarded", "process38_level_unit")
WEIGHTS = (.25, 1.)
KEYS = ("fold", "seed", "arm", "predictor", "synthetic_weight")
GROUPS = ("fold", "arm", "predictor", "synthetic_weight")
METRICS, COUNTS = style_reference.METRICS, style_reference.COUNTS
FOLD_LABELS = {"main": "主验证期", "historical_2020": "2020验证期", "historical_2021": "2021验证期"}
LABELS = {"parent_epoch100": "父模型100轮", "continuation_control": "继续训练λ=0",
          "temporal_0p1": "时序约束λ=0.1", "temporal_1": "时序约束λ=1",
          "training_selected": "训练内选定", "bootstrap": "配额重采样"}
MM, UNIT = 1 / 25.4, "μg·m⁻³"
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    path = Path(path)
    HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")


def read_json(path):
    path = Path(path)
    HASHES[str(path)] = sha(path)
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, data):
    data.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def boolean_column(data, name):
    if data[name].dtype != bool:
        text = data[name].astype(str).str.lower()
        assert text.isin(["true", "false"]).all(), name
        data[name] = text.eq("true")


def load_complete():
    if not (OUT / "experiment_complete.json").exists():
        return None
    complete = read_json(OUT / "experiment_complete.json")
    if complete.get("completed") is not True:
        return None
    metrics = read_csv(OUT / "validation_metrics.csv")
    bins = read_csv(OUT / "concentration_bin_metrics.csv")
    selection = read_json(OUT / "generator_selection_frozen.json")
    protocol = read_json(OUT / "protocol_before_training.json")["protocol"]
    training = read_json(OUT / "generator_training_complete.json")
    fit_counts = read_csv(OUT / "predictor_fit_counts.csv")
    assert len(metrics) == complete["prediction_rows"] == 216
    assert not metrics.duplicated(list(KEYS)).any()
    assert set(metrics.fold) == set(FOLDS) and set(metrics.seed) == set(SEEDS)
    assert set(metrics.arm) == set(ARMS) and set(metrics.predictor) == set(PREDICTORS)
    assert set(metrics.synthetic_weight) == set(WEIGHTS)
    boolean_column(metrics, "prediction_available")
    assert int(metrics.prediction_available.sum()) == complete["prediction_available"]
    assert metrics.groupby(list(GROUPS)).seed.nunique().eq(3).all()
    good = metrics.loc[metrics.prediction_available]
    bad = metrics.loc[~metrics.prediction_available]
    assert good[list(METRICS)].notna().all().all()
    assert np.isfinite(good[list(METRICS)]).all().all()
    assert bad[list(METRICS)].isna().all().all(), "Failed generation must not acquire numeric scores."
    assert good.groupby("fold")["n"].nunique().eq(1).all()
    assert good.groupby("fold")["n_generated"].nunique().eq(1).all(), "All valid arms must retain the same quota."
    assert len(bins) == 5 * len(good)
    assert not bins.duplicated([*KEYS, "bin_index"]).any()
    assert bins.bin_index.isin(range(5)).all()
    valid_keys = pd.MultiIndex.from_frame(good[list(KEYS)])
    assert pd.MultiIndex.from_frame(bins[list(KEYS)]).isin(valid_keys).all()
    bin_n = bins.groupby(list(KEYS))["n"].sum().sort_index()
    pd.testing.assert_series_equal(bin_n, good.set_index(list(KEYS))["n"].sort_index(), check_names=False)
    assert complete["new_GAN_warm_starts"] == training["new_weight_warm_starts"] == 27
    assert training["temporal_arms"] == 18 and training["continuation_controls"] == 9
    assert training["optimizer_reset"] and not training["precise_resume"]
    assert complete["old_parent_generators_reused"] == 9 and complete["new_gate_fits"] == 0
    assert int(fit_counts.actual_new_regressor_fits.sum()) == complete["actual_new_regressor_fits"]
    assert fit_counts.gate_fits.eq(0).all() and fit_counts.gate_real_only_reused.eq(True).all()
    assert selection["A_selects"] and selection["B_audit_only"] and selection["no_downstream_metrics_loaded"]
    assert len(selection["decisions"]) == 9
    assert complete["no_outer_used_for_selection"] and complete["no_test_scoring"]
    assert complete["not_a_new_blind_test"] and not complete["old_incumbents_replaced"]
    assert complete["all_unqualified_gans_preserved_and_not_fitted"]
    assert protocol["primary_loss_contrast"].startswith("temporal_1 vs continuation_control")
    assert protocol["primary_weight"] == .25 and protocol["secondary_weight"] == 1.
    assert protocol["source_sha256"] == sha(ROOT / "data/supplied_data.csv")
    return metrics, bins, selection, protocol, complete


def generator_tables(selection):
    rows, group_rows, log_rows, initial_rows = [], [], [], []
    decisions = {(r["fold"], int(r["seed"])): r for r in selection["decisions"]}
    for fold in FOLDS:
        for seed in SEEDS:
            base = OUT / f"fold_{fold}/seed_{seed}"
            loaded = {}
            for arm in GEN_ARMS:
                path = base / arm / "generative_audit.json"
                audit = read_json(path)
                loaded[arm] = audit
                assert sha(audit["checkpoint"]) == audit["checkpoint_sha256"]
                assert audit["checkpoint_epoch"] == (100 if arm == "parent_epoch100" else 120)
                assert audit["temporal_probe"]["B_never_selects"]
                assert audit["temporal_probe"]["A_noise_seed"] == seed + 40001
                assert audit["temporal_probe"]["B_noise_seed"] == seed + 50001
                assert audit["noise_probe"]["generator_eval"] and audit["noise_probe"]["dropout_disabled"]
                assert audit["noise_probe"]["contexts"] == 128 and audit["noise_probe"]["noise_per_context"] == 16
                for bank in ("A", "B"):
                    assert audit["temporal_" + bank]["complete_eligible_census"]
                    assert audit["temporal_" + bank]["covariance_scope"] == "weighted empirical population, ddof=0"
                if arm != "parent_epoch100":
                    done = read_json(base / arm / "training_complete.json")
                    inventory = read_json(base / arm / "warm_start_inventory.json")
                    log = read_csv(base / arm / "training_losses.csv")
                    assert done["completed"] and done["actual_gan_fits"] == 1
                    assert not done["exact_continuation"] and done["new_adam_optimizers"]
                    assert done["no_extra_warmup"] and done["lambda_zero_is_new_fit"]
                    assert done["frozen_buffers_unchanged"] and not done["probes_used_for_selection"]
                    assert inventory["reset_seed"] == seed + 26011
                    assert len(log) == 20 and log.epoch.tolist() == list(range(101, 121))
                    assert log.additional_epoch.tolist() == list(range(1, 21))
                    numeric = log.select_dtypes(include="number")
                    assert np.isfinite(numeric).all().all()
                    cfg = inventory["config"]
                    formula = (log.adversarial + cfg["reconstruction_weight"] * log.reconstruction +
                               cfg["moment_weight"] * log.moments + cfg["peak_weight"] * log.peak +
                               cfg["physics_weight"] * (log.diffusion + log.chemistry) +
                               cfg["class_consistency_weight"] * log.class_consistency +
                               cfg["within_class_weight"] * log.within_class_moments +
                               inventory["temporal_weight"] * log.temporal_consistency)
                    np.testing.assert_allclose(log.generator_total, formula, rtol=1e-5, atol=2e-5)
                    log_rows.append(log.assign(fold=fold, seed=seed, arm=arm))
                    initial_rows.append({"fold": fold, "seed": seed, "arm": arm,
                        "reset_seed": inventory["reset_seed"], "cpu_rng": inventory["initial_cpu_rng_sha256"],
                        "cuda_rng": json.dumps(inventory["initial_cuda_rng_sha256"]),
                        **inventory["initial_state_sha256"], "context": inventory["context_sha256"],
                        "real": inventory["real_sha256"], "ids": inventory["endpoint_ids_sha256"],
                        "labels": inventory["labels_sha256"], "sampling": inventory["sampling_sha256"]})
            decision = decisions[(fold, seed)]
            chosen = decision["selected"]
            assert chosen in GEN_ARMS
            assert sha(base / chosen / "generative_audit.json") == decision["selected_audit_sha256"]
            assert sha(base / chosen / "synthetic.csv") == decision["selected_synthetic_sha256"]
            loaded["training_selected"] = loaded[chosen]
            for arm, audit in loaded.items():
                quality = audit["quality"]
                r = {"fold": fold, "seed": seed, "arm": arm,
                     "source_profile": chosen if arm == "training_selected" else arm,
                     "checkpoint_epoch": audit["checkpoint_epoch"], "noise_sensitivity": audit["noise_sensitivity"],
                     "noise_ratio_to_parent": audit["noise_sensitivity"] / loaded["parent_epoch100"]["noise_sensitivity"],
                     **{"quality_" + k: v for k, v in quality.items()},
                     **{"noise_std_" + k: v for k, v in audit["noise_std_by_field"].items()}}
                for bank in ("A", "B"):
                    time, original = audit["temporal_" + bank], audit["original_" + bank]
                    for field in ("loss", "mean", "delta_cov", "history_cov", "represented_groups"):
                        r[f"time_{bank}_{field}"] = time[field]
                    for field in ("score", "reconstruction", "moments", "qualified", "minimum_class_matching_fraction"):
                        # Original probe early failure omits reconstruction and
                        # moment fields; preserve that absence, never zero-fill.
                        r[f"original_{bank}_{field}"] = original.get(field)
                    for group in time["group_results"]:
                        gr = {"fold": fold, "seed": seed, "arm": arm, "source_profile": r["source_profile"],
                              "bank": bank, "group": group["group"], "group_name": group["name"],
                              "n_rows": group["n_rows"], "frozen_quota_mass": group["frozen_quota_mass"],
                              "represented": group["represented"], "mean": group["mean"],
                              "delta_cov": group["delta_cov"], "history_cov": group["history_cov"]}
                        for i, field in enumerate(("PM25", "log1p_DI", "NO2", "RI_proxy")):
                            gr["delta_mean_residual_" + field] = None if group["mean_delta_residual_raw"] is None else group["mean_delta_residual_raw"][i]
                        group_rows.append(gr)
                rows.append(r)
    generators = pd.DataFrame(rows)
    assert len(generators) == 45
    assert generators.loc[generators.arm.eq("parent_epoch100"), "quality_passed"].eq(True).all()
    assert generators.loc[generators.arm.eq("training_selected"), "quality_passed"].eq(True).all()
    initial = pd.DataFrame(initial_rows)
    hashes = [c for c in initial if c not in ("fold", "seed", "arm")]
    assert initial.groupby(["fold", "seed"])[hashes].nunique(dropna=False).eq(1).all().all()
    save("generator_per_seed.csv", generators)
    save("generator_A_B_group_residuals.csv", pd.DataFrame(group_rows))
    save("training_epoch_losses.csv", pd.concat(log_rows, ignore_index=True))
    save("paired_initial_hashes.csv", initial)
    save("frozen_training_choices.csv", pd.DataFrame(selection["decisions"]))
    fields = [c for c in generators.select_dtypes(include="number") if c not in ("seed", "checkpoint_epoch")]
    specs = {"seed_count": ("seed", "nunique"), "original_gate_pass_count": ("quality_passed", "sum"),
             "original_A_qualified_count": ("original_A_qualified", "sum"), "original_B_qualified_count": ("original_B_qualified", "sum")}
    for field in fields:
        specs[field + "_mean"], specs[field + "_sd"] = (field, "mean"), (field, "std")
    summary = generators.groupby(["fold", "arm"], as_index=False, sort=False).agg(**specs)
    assert len(summary) == 15 and summary.seed_count.eq(3).all()
    save("generator_three_seed_mean_sd.csv", summary)
    return generators, summary


def predictive_tables(metrics, bins):
    specs = {"planned_seed_count": ("seed", "nunique"), "available_seed_count": ("prediction_available", "sum")}
    for count in COUNTS:
        specs[count] = (count, "first")
    for field in METRICS:
        specs[field + "_mean"], specs[field + "_sd"] = (field, "mean"), (field, "std")
    summary = metrics.groupby(list(GROUPS), as_index=False, sort=False).agg(**specs)
    summary["complete_three_seed"] = summary.available_seed_count.eq(3)
    assert len(summary) == 72 and summary.planned_seed_count.eq(3).all()
    save("validation_per_seed.csv", metrics)
    save("validation_three_seed_mean_sd.csv", summary)
    save("validation_missing_prediction_rows.csv", metrics.loc[~metrics.prediction_available])
    # Retain every planned arm/bin, including failures; n counts refer to the
    # same observed dates and are known even when an arm has no prediction.
    counts = bins.groupby(["fold", "bin_index"])["n"].agg(["first", "nunique"])
    assert counts["nunique"].eq(1).all()
    grid = pd.MultiIndex.from_product([FOLDS, ARMS, PREDICTORS, WEIGHTS, range(5)], names=[*GROUPS, "bin_index"]).to_frame(index=False)
    grouped = bins.groupby([*GROUPS, "bin_index"], as_index=False, sort=False).agg(
        available_seed_count=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        bias_mean=("bias", "mean"), bias_sd=("bias", "std"))
    grouped = grid.merge(grouped, how="left", on=[*GROUPS, "bin_index"], validate="one_to_one")
    grouped["available_seed_count"] = grouped.available_seed_count.fillna(0).astype(int)
    grouped = grouped.merge(counts["first"].rename("n").reset_index(), on=["fold", "bin_index"], validate="many_to_one")
    grouped["complete_three_seed"] = grouped.available_seed_count.eq(3)
    save("concentration_bin_three_seed_mean_sd.csv", grouped)
    return summary, grouped


def prediction_audit_and_cases(metrics, selection):
    canonical, predictions, peak = {}, {}, []
    chosen = {(r["fold"], int(r["seed"])): r["selected"] for r in selection["decisions"]}
    for r in metrics.itertuples():
        key = (r.fold, r.seed, r.arm, r.predictor, r.synthetic_weight)
        path = OUT / f"fold_{r.fold}/seed_{r.seed}/predictors/{r.arm}/weight_{r.synthetic_weight:g}/{r.predictor}/predictions.csv"
        if not r.prediction_available:
            assert not path.exists(), "A failed arm must not expose stale predictions."
            if r.fold == "main":
                peak.append(dict(zip(KEYS, key), prediction_available=False, observed_pm25=231.2,
                                 predicted_pm25=None, bias=None))
            continue
        p = read_csv(path)
        assert len(p) == int(r.n) and p.date.is_unique
        obs = p[["date", "observed_pm25"]]
        if r.fold not in canonical:
            canonical[r.fold] = obs
        else:
            pd.testing.assert_frame_equal(obs, canonical[r.fold], check_exact=True)
        y, yh = p.observed_pm25.to_numpy(float), p.predicted_pm25.to_numpy(float)
        assert np.isfinite(yh).all()
        for tag, mask in [("all", np.ones(len(y), bool)), ("pollution", y > 75), ("gt115", y > 115),
                          ("gt150", y > 150), ("clean", y <= 75)]:
            e = yh[mask] - y[mask]
            np.testing.assert_allclose(getattr(r, "rmse_" + tag), np.sqrt(np.mean(e * e)), rtol=1e-12, atol=1e-10)
            np.testing.assert_allclose(getattr(r, "bias_" + tag), np.mean(e), rtol=1e-12, atol=1e-10)
        predictions[key] = yh
        if r.fold == "main":
            case = p.loc[p.date.eq("2023-01-10")]
            assert len(case) == 1 and float(case.iloc[0].observed_pm25) == 231.2
            value = float(case.iloc[0].predicted_pm25)
            peak.append(dict(zip(KEYS, key), prediction_available=True, observed_pm25=231.2,
                             predicted_pm25=value, bias=value - 231.2))
    for key, values in predictions.items():
        fold, seed, arm, predictor, weight = key
        if arm == "training_selected":
            source = chosen[(fold, seed)]
            assert (fold, seed, source, predictor, weight) in predictions
            np.testing.assert_array_equal(values, predictions[(fold, seed, source, predictor, weight)])
    obs_hashes = {fold: _observation_hash(obs) for fold, obs in canonical.items()}
    save("peak_20230110_all_runs.csv", pd.DataFrame(peak))
    return pd.DataFrame(peak), obs_hashes


def _observation_hash(obs):
    digest = hashlib.sha256()
    digest.update("\n".join(obs.date).encode("ascii"))
    digest.update(np.ascontiguousarray(obs.observed_pm25.to_numpy(float)).tobytes())
    return digest.hexdigest()


def predictive_contrasts(metrics):
    comparisons = [("continuation_control", "temporal_1", "lambda1_vs_matched_lambda0_primary"),
                   ("continuation_control", "temporal_0p1", "lambda0p1_vs_matched_lambda0_secondary"),
                   ("parent_epoch100", "continuation_control", "continuation_vs_parent"),
                   ("parent_epoch100", "training_selected", "training_A_workflow_vs_parent"),
                   ("bootstrap", "parent_epoch100", "parent_GAN_vs_matched_bootstrap"),
                   ("bootstrap", "temporal_1", "lambda1_vs_matched_bootstrap"),
                   ("bootstrap", "training_selected", "training_A_workflow_vs_matched_bootstrap")]
    pair_keys = ["fold", "seed", "predictor", "synthetic_weight"]
    rows = []
    for before, after, label in comparisons:
        b = metrics.loc[metrics.arm.eq(before)].drop(columns="arm")
        a = metrics.loc[metrics.arm.eq(after)].drop(columns="arm")
        merged = a.merge(b, on=pair_keys, suffixes=("_after", "_before"), validate="one_to_one")
        for r in merged.to_dict("records"):
            valid = bool(r["prediction_available_before"] and r["prediction_available_after"])
            d = {"contrast": label, "before_arm": before, "after_arm": after,
                 **{k: r[k] for k in pair_keys}, "paired_available": valid,
                 "before_available": r["prediction_available_before"], "after_available": r["prediction_available_after"]}
            for metric in METRICS:
                bv, av = r[metric + "_before"], r[metric + "_after"]
                d[metric + "_before"], d[metric + "_after"] = bv, av
                d[metric + "_difference"] = av - bv if valid else np.nan
                if metric.startswith(("rmse", "mae")):
                    d[metric + "_change_pct"] = 100 * (av / bv - 1) if valid else np.nan
                if metric.startswith("bias"):
                    d[metric + "_absolute_bias_change_pct"] = 100 * (abs(av) / max(abs(bv), 1e-8) - 1) if valid else np.nan
            rows.append(d)
    contrasts = pd.DataFrame(rows)
    save("predictive_matched_contrasts_per_seed.csv", contrasts)
    save("predictive_matched_contrasts_mean_sd.csv", summarize_pairs(contrasts, ["contrast", "fold", "predictor", "synthetic_weight"]))
    weight_rows = []
    for arm in ARMS:
        b = metrics.loc[metrics.arm.eq(arm) & metrics.synthetic_weight.eq(.25)].drop(columns="synthetic_weight")
        a = metrics.loc[metrics.arm.eq(arm) & metrics.synthetic_weight.eq(1.)].drop(columns="synthetic_weight")
        merged = a.merge(b, on=["fold", "seed", "arm", "predictor"], suffixes=("_after", "_before"), validate="one_to_one")
        for r in merged.to_dict("records"):
            valid = bool(r["prediction_available_before"] and r["prediction_available_after"])
            d = {k: r[k] for k in ("fold", "seed", "arm", "predictor")}
            d.update(contrast="synthetic_weight1_vs_0p25", paired_available=valid)
            for metric in METRICS:
                bv, av = r[metric + "_before"], r[metric + "_after"]
                d[metric + "_difference"] = av - bv if valid else np.nan
                if metric.startswith(("rmse", "mae")):
                    d[metric + "_change_pct"] = 100 * (av / bv - 1) if valid else np.nan
            weight_rows.append(d)
    weight_data = pd.DataFrame(weight_rows)
    save("synthetic_weight_contrasts_per_seed.csv", weight_data)
    save("synthetic_weight_contrasts_mean_sd.csv", summarize_pairs(weight_data, ["contrast", "fold", "arm", "predictor"]))
    return contrasts


def summarize_pairs(data, group_keys):
    specs = {"planned_seed_count": ("seed", "nunique"), "available_pair_count": ("paired_available", "sum")}
    for column in data:
        if column.endswith(("_difference", "_change_pct")):
            specs[column + "_mean"], specs[column + "_sd"] = (column, "mean"), (column, "std")
    result = data.groupby(group_keys, as_index=False, sort=False).agg(**specs)
    result["complete_three_pairs"] = result.available_pair_count.eq(3)
    assert result.planned_seed_count.eq(3).all()
    return result


def generator_contrasts(generators):
    columns = ["time_A_loss", "time_B_loss", "time_A_mean", "time_B_mean", "time_A_delta_cov", "time_B_delta_cov",
               "time_A_history_cov", "time_B_history_cov", "noise_sensitivity", "original_A_score", "original_B_score"]
    rows = []
    for before, after, contrast in [("continuation_control", "temporal_1", "lambda1_vs_matched_lambda0_primary"),
                                    ("continuation_control", "temporal_0p1", "lambda0p1_vs_matched_lambda0_secondary"),
                                    ("parent_epoch100", "continuation_control", "continuation_vs_parent"),
                                    ("parent_epoch100", "training_selected", "training_A_workflow_vs_parent")]:
        b = generators.loc[generators.arm.eq(before)].drop(columns="arm")
        a = generators.loc[generators.arm.eq(after)].drop(columns="arm")
        merged = a.merge(b, on=["fold", "seed"], suffixes=("_after", "_before"), validate="one_to_one")
        for r in merged.to_dict("records"):
            d = {"contrast": contrast, "fold": r["fold"], "seed": r["seed"],
                 "before_original_gate_passed": r["quality_passed_before"], "after_original_gate_passed": r["quality_passed_after"]}
            for field in columns:
                bv, av = r[field + "_before"], r[field + "_after"]
                d[field + "_before"], d[field + "_after"] = bv, av
                d[field + "_difference"] = av - bv
                d[field + "_change_pct"] = 100 * (av / bv - 1) if pd.notna(bv) and bv != 0 else np.nan
            rows.append(d)
    pairs = pd.DataFrame(rows)
    save("generative_matched_contrasts_per_seed.csv", pairs)
    specs = {"seed_count": ("seed", "nunique"), "before_pass_count": ("before_original_gate_passed", "sum"),
             "after_pass_count": ("after_original_gate_passed", "sum")}
    for c in pairs:
        if c.endswith(("_difference", "_change_pct")):
            specs[c + "_mean"], specs[c + "_sd"] = (c, "mean"), (c, "std")
    result = pairs.groupby(["contrast", "fold"], as_index=False, sort=False).agg(**specs)
    save("generative_matched_contrasts_mean_sd.csv", result)
    return result


def three_panel_figure(table, cases, fields, ylabels, count_column=None):
    fig, axes = plt.subplots(2, 2, figsize=(160 * MM, 140 * MM))
    fig.subplots_adjust(left=.13, right=.97, bottom=.105, top=.975, wspace=.34, hspace=.30)
    markers = ("o", "s", "^", "D", "v")
    offsets = np.linspace(-.18, .18, len(cases))
    for panel, (ax, field, ylabel) in enumerate(zip((axes[0, 0], axes[0, 1], axes[1, 0]), fields, ylabels)):
        extents = []
        for arm, marker, offset in zip(cases, markers, offsets):
            part = table.loc[table.arm.eq(arm)].set_index("fold").loc[list(FOLDS)]
            y, sd = part[field + "_mean"].to_numpy(float), part[field + "_sd"].to_numpy(float)
            use = np.isfinite(y) & np.isfinite(sd)
            if count_column is not None:
                use &= part[count_column].eq(3).to_numpy()
            if use.any():
                ax.errorbar(np.arange(3)[use] + offset, y[use], yerr=sd[use], fmt=marker,
                            color="black", markersize=3.1, markerfacecolor="white", markeredgewidth=.5,
                            capsize=1.4, capthick=.5, elinewidth=.5)
                extents.extend(np.r_[y[use] - sd[use], y[use] + sd[use]])
            if not use.all() and count_column is not None:
                for index in np.flatnonzero(~use):
                    ax.text(index + offset, .045 + .08 * cases.index(arm),
                            f"NA\n{int(part.iloc[index][count_column])}/3", transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=6.)
        extents = np.asarray(extents)
        if field.startswith("rmse"):
            ax.set_ylim(0, np.ceil(extents.max() / 10) * 10 + 3)
        elif field == "quality_corr_pm_ri_proxy":
            ax.set_ylim(min(-.04, np.floor(extents.min() * 10) / 10 - .02), max(.04, np.ceil(extents.max() * 10) / 10 + .02))
            ax.axhline(0, color="black", ls=(0, (4, 3)), lw=.5)
        elif field == "noise_ratio_to_parent":
            ax.set_ylim(0, max(1.15, extents.max() * 1.1))
            ax.axhline(1, color="black", ls=(0, (4, 3)), lw=.5)
        else:
            ax.set_ylim(0, extents.max() * 1.16)
        ax.set_xlim(-.42, 2.42)
        ax.set_xticks(range(3), ["主验证", "2020", "2021"])
        ax.set_ylabel(ylabel, labelpad=3)
        ax.text(.035, .96, chr(97 + panel) + ".", transform=ax.transAxes, va="top")
        style_reference.open_axes(ax)
    axes[1, 1].set_axis_off()
    handles = [Line2D([], [], color="black", marker=marker, linestyle="none", markerfacecolor="white",
                      markeredgewidth=.5, markersize=3.1, label=LABELS[arm]) for arm, marker in zip(cases, markers)]
    axes[1, 1].legend(handles=handles, loc="center", handlelength=1.8, labelspacing=.7, handletextpad=.55)
    if count_column is not None and not table[count_column].eq(3).all():
        axes[1, 1].text(.12, .13, "NA：原资格失败；数字为可用种子数", transform=axes[1, 1].transAxes, fontsize=6.5)
    return fig


def figure_bins(grouped):
    cases = ("parent_epoch100", "continuation_control", "temporal_1", "training_selected", "bootstrap")
    data = grouped.loc[grouped.fold.eq("main") & grouped.predictor.eq("history26_guarded") & grouped.synthetic_weight.eq(.25)]
    parts = [data.loc[data.arm.eq(arm)].sort_values("bin_index") for arm in cases]
    counts = parts[0].n.to_numpy()
    assert all(np.array_equal(part.n, counts) for part in parts)
    fig = plt.figure(figsize=(160 * MM, 159 * MM))
    axes = (fig.add_axes([.10, .55, .87, .435]), fig.add_axes([.10, .075, .87, .43]))
    markers, styles = ("o", "s", "^", "D", "v"), ("-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)))
    offsets = np.linspace(-.05, .05, len(cases))
    for panel, field in enumerate(("rmse", "bias")):
        ax = axes[panel]
        extents = []
        for part, arm, marker, line, offset in zip(parts, cases, markers, styles, offsets):
            use = part.complete_three_seed.to_numpy() & part.n.gt(0).to_numpy()
            y, sd = part[field + "_mean"].to_numpy(float), part[field + "_sd"].to_numpy(float)
            # NaN creates an explicit gap instead of connecting across an empty
            # interval or a missing arm. No zero substitution is allowed.
            y[~use], sd[~use] = np.nan, np.nan
            ax.errorbar(np.arange(5) + offset, y, yerr=sd, color="black", marker=marker,
                        linestyle=line, lw=.65, markersize=3., markerfacecolor="white", markeredgewidth=.5,
                        capsize=1.3, capthick=.5, elinewidth=.5)
            extents.extend(np.r_[y[use] - sd[use], y[use] + sd[use]])
        extents = np.asarray(extents)
        ax.set_xlim(-.42, 4.42)
        ax.set_xticks(range(5), ["≤35", "(35,75]", "(75,115]", "(115,150]", ">150"])
        ax.set_xlabel("观测浓度区间/(" + UNIT + ")", labelpad=3)
        ax.set_ylabel(("RMSE" if field == "rmse" else "平均偏差") + "/(" + UNIT + ")", labelpad=3)
        ax.text(.025, .975, chr(97 + panel) + ".", transform=ax.transAxes, va="top")
        style_reference.open_axes(ax)
        if panel == 0:
            ax.set_ylim(0, np.ceil(extents.max() / 25) * 25 + 10)
            for x, count in enumerate(counts):
                ax.text(x, .94, f"$n$={count}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
            handles = [Line2D([], [], color="black", marker=m, linestyle=s, markerfacecolor="white",
                              markersize=3., markeredgewidth=.5, lw=.65, label=LABELS[a]) for a, m, s in zip(cases, markers, styles)]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(.025, .80), borderpad=0,
                      handlelength=2.4, handletextpad=.55, labelspacing=.4)
        else:
            ax.set_ylim(np.floor(extents.min() / 25) * 25 - 5, max(15, np.ceil(extents.max() / 10) * 10 + 5))
            ax.axhline(0, color="black", lw=.5, ls=(0, (4, 3)))
    return fig


def write_report(summary, generators, gen_summary, gen_pairs, contrasts, selection, complete, peak):
    primary = summary.loc[summary.predictor.eq("history26_guarded") & summary.synthetic_weight.eq(.25)].copy()
    core = primary.loc[primary.arm.isin(["parent_epoch100", "continuation_control", "temporal_1", "training_selected", "bootstrap"])]
    columns = ["fold", "arm", "available_seed_count", "rmse_all_mean", "rmse_pollution_mean", "rmse_gt115_mean",
               "rmse_gt150_mean", "bias_pollution_mean", "bias_gt150_mean", "rmse_clean_mean",
               "pollution_precision_mean", "pollution_recall_mean"]
    save("primary_history26_weight0p25.csv", primary)
    paired = summarize_pairs(contrasts, ["contrast", "fold", "predictor", "synthetic_weight"])
    main_pair = paired.loc[paired.contrast.eq("lambda1_vs_matched_lambda0_primary") &
                           paired.predictor.eq("history26_guarded") & paired.synthetic_weight.eq(.25)]
    costs = main_pair[["fold", "available_pair_count", "rmse_all_change_pct_mean", "rmse_pollution_change_pct_mean",
                       "rmse_gt150_change_pct_mean", "rmse_clean_change_pct_mean", "bias_pollution_difference_mean"]]
    save("primary_matched_continuation_changes.csv", costs)
    gates = gen_summary[["fold", "arm", "original_gate_pass_count", "original_A_qualified_count", "original_B_qualified_count"]]
    save("original_qualification_counts.csv", gates)
    time_table = gen_pairs.loc[gen_pairs.contrast.eq("lambda1_vs_matched_lambda0_primary"),
        ["fold", "before_pass_count", "after_pass_count", "time_A_loss_change_pct_mean", "time_B_loss_change_pct_mean",
         "noise_sensitivity_change_pct_mean", "original_A_score_change_pct_mean", "original_B_score_change_pct_mean"]]
    save("primary_temporal_and_noise_changes.csv", time_table)
    cost_display = costs.rename(columns={"fold": "验证期", "available_pair_count": "有效配对数",
        "rmse_all_change_pct_mean": "整体变化/%", "rmse_pollution_change_pct_mean": ">75误差变化/%",
        "rmse_gt150_change_pct_mean": ">150误差变化/%", "rmse_clean_change_pct_mean": "≤75误差变化/%",
        "bias_pollution_difference_mean": ">75偏差变化"})
    cost_display["验证期"] = cost_display["验证期"].map(FOLD_LABELS)
    time_display = time_table[["fold", "time_B_loss_change_pct_mean", "noise_sensitivity_change_pct_mean"]].rename(
        columns={"fold": "验证期", "time_B_loss_change_pct_mean": "B时间矩变化/%", "noise_sensitivity_change_pct_mean": "噪声响应变化/%"})
    time_display["验证期"] = time_display["验证期"].map(FOLD_LABELS)
    choices = pd.Series([r["selected"] for r in selection["decisions"]]).value_counts().to_dict()
    main = main_pair.loc[main_pair.fold.eq("main")].iloc[0]
    if int(main.available_pair_count) < 3:
        conclusion = f"主对照仅有{int(main.available_pair_count)}/3对有效预测，不能写成完整三种子收益。原约束门槛保持，失败结果没有补零或替换；本轮不替换旧主方案。"
    elif main.rmse_pollution_change_pct_mean >= 0:
        conclusion = ("主对照没有降低主验证期PM₂.₅>75日期的RMSE。>150日期RMSE的配对变化为"
                      f"{main.rmse_gt150_change_pct_mean:+.2f}%（仅3天），仍不足以认定极端低估解决。"
                      "时间矩改善不能直接解释为预测改善；本轮保留旧主方案。")
    elif main.rmse_all_change_pct_mean > 0 or main.rmse_clean_change_pct_mean > 0:
        conclusion = "主对照高值误差下降伴随整体或普通日成本，尚不能据此替换旧主方案。"
    else:
        conclusion = "主对照在主验证期得到误差改善；仍属于既有验证集探索结果，本轮没有据外层选择赢家或替换旧主方案。"
    cases = peak.loc[peak.seed.eq(42) & peak.predictor.eq("history26_guarded") & peak.synthetic_weight.eq(.25) &
                     peak.arm.isin(["parent_epoch100", "continuation_control", "temporal_1", "training_selected"])]
    short = [f"本轮从原第100轮G/D/mapping出发，每组额外20轮，新增27次GAN训练（9个λ=0对照、18个λ=0.1/1分支）。使用新Adam，属于warm-start，不是精确续训；原损失系数和生成资格没有放宽。回归实际新增拟合{complete['actual_new_regressor_fits']}次，复用原真实数据门控，0次新门控拟合。", "",
        "主对照固定λ=1对同样继续20轮的λ=0，使用原历史26训练内方案、合成权重0.25。配对百分比先按相同seed计算，再汇总均值。", "",
        cost_display.round(2).to_markdown(index=False), "", conclusion, "",
        "生成端分别检查时间保真、随机噪声多样性和原物化资格。下表为λ=1相对λ=0：", "",
        time_display.round(2).to_markdown(index=False), "",
        f"A训练探针冻结选定结果：{json.dumps(choices, ensure_ascii=False)}。B只审计，不重选；A/B使用参与训练的历史配不同固定噪声，并非未见数据验证。", "",
        "最高日2023-01-10观测231.2，固定seed42各方案：", "",
        cases[["arm", "prediction_available", "predicted_pm25", "bias"]].assign(
            arm=lambda d: d.arm.map(LABELS)).rename(columns={"arm": "方案", "prediction_available": "有预测",
                                                           "predicted_pm25": "估计浓度", "bias": "偏差"}).round(2).to_markdown(index=False), "",
        "λ=0.1、训练A选定流程、process38固定unit/leaf20回归、合成权重1及同输入配额重采样均另列，未按外层误差改选方法或种子。历史使用前日及更早已测浓度滚动更新，属于当日估计；既有验证集不是新盲测。>150日期仍仅3/2/7天。"]
    (REPORT / "简短汇报.md").write_text("\n".join(short), encoding="utf-8")
    long = short + ["", "生成端主配对完整对照：", "", time_table.round(3).to_markdown(index=False), "",
                   "主历史26/.25完整方案结果：", "", core[columns].round(3).to_markdown(index=False), "",
                   "全部原资格统计（通过数/3）：", "", gates.to_markdown(index=False), "",
                   "完整72个方案组见validation_three_seed_mean_sd.csv；每组保留计划与可用seed数。缺少任一种子的图示组记NA，CSV中可用子集均值带明确数量，不当作三种子结论。误差棒是种子间样本标准差，不是置信区间。", "",
                   "噪声指标为128个固定context、每个16次独立噪声、eval模式下输出标准差的均值，按训练幅度归一及PM=.5、其他变量共.5加权；它衡量噪声响应，并不证明全部分布的多样性恢复。A/B时序矩损失是配额加权全训练eligible census的条件均值、D协方差和D-H协方差误差；不是验证预测误差。", "",
                   "生成资格统计独立于时间损失，包含原PM-DI非正、PM-RI非负、完整配额、AP类归属、范围/硬恒等式与峰值上限。统计性物化约束及MDA8的RI代理不等同于完整化学动力学。没有用测试数据、验证真值路由、验证选择种子或外层重选系数。", "",
                   "配额和每条合成样本权重是独立条件；权重1相对.25的影响单独列，不能归于时序约束。新损失对照λ1/λ0两组均新训练20轮，父100/λ0对照只用于继续训练效应。训练A选定结果与其源分支预测完全一致，不是额外集成。"]
    (REPORT / "完整结果.md").write_text("\n".join(long), encoding="utf-8")
    captions = ["图1 生成端诊断：B全eligible训练census时序矩偏差（a），固定context噪声响应相对原父模型的比值（b），最终接受集PM₂.₅与RI代理相关系数（c）。符号与误差棒为3种子均值±样本标准差；b的比值逐种子计算，虚线为1，c的虚线为原RI方向零界限。B不参与重选，训练历史参与学习，因此该图不代表未见时段预测能力。原方向门槛的逐组通过数另存CSV；低时间误差不能替代原生成资格。", "",
                "图2 主回归方案（history26、原训练内guarded配置、合成权重.25）三折整体RMSE（a）、PM₂.₅>75日期RMSE（b）与≤75日期RMSE（c）。λ1对同20轮λ0是主损失对照；训练内选定分支只用训练A冻结。误差棒为3种子样本标准差；资格失败组不给零分，缺少任一种子的组标NA及可用数量。", "",
                "图3 主验证期同主回归方案的固定浓度区间RMSE（a）与平均偏差（b）。n为实际日期数，偏差为估计减观测，误差棒为3种子样本标准差；空区间或缺少种子的组留空，完整数据及资格计数另存CSV。>150只有3天，不能据少数种子或单日宣布极端低估已解决。", "",
                "新拟合27次GAN均为旧第100轮权重warm-start、新Adam、额外20轮，并非精确续训。原约束未放宽，未新增测试评价，旧主方案没有替换。"]
    (REPORT / "图注.md").write_text("\n".join(captions), encoding="utf-8")


def main():
    loaded = load_complete()
    if loaded is None:
        print(json.dumps({"status": "awaiting_complete", "partial_results_published": False}))
        return
    metrics, bins, selection, protocol, complete = loaded
    FIGURES.mkdir(parents=True, exist_ok=True)
    generators, gen_summary = generator_tables(selection)
    gate_lookup = generators.set_index(["fold", "seed", "arm"])["quality_passed"]
    decisions = {(r["fold"], int(r["seed"])): r["selected"] for r in selection["decisions"]}
    for row in metrics.itertuples():
        if row.arm != "bootstrap":
            assert bool(row.prediction_available) == bool(gate_lookup.loc[(row.fold, row.seed, row.arm)])
        assert row.source_profile == (decisions[(row.fold, row.seed)] if row.arm == "training_selected" else row.arm)
    summary, bin_summary = predictive_tables(metrics, bins)
    peak, observation_hashes = prediction_audit_and_cases(metrics, selection)
    contrasts = predictive_contrasts(metrics)
    gen_pairs = generator_contrasts(generators)
    write_report(summary, generators, gen_summary, gen_pairs, contrasts, selection, complete, peak)
    style_reference.style()
    primary = summary.loc[summary.predictor.eq("history26_guarded") & summary.synthetic_weight.eq(.25)]
    cases = ("parent_epoch100", "continuation_control", "temporal_1", "training_selected", "bootstrap")
    save("figure1_generator_cases.csv", gen_summary.loc[gen_summary.arm.isin(GEN_ARMS)])
    save("figure2_primary_predictive_cases.csv", primary.loc[primary.arm.isin(cases)])
    save("figure3_main_bin_cases.csv", bin_summary.loc[bin_summary.fold.eq("main") &
        bin_summary.predictor.eq("history26_guarded") & bin_summary.synthetic_weight.eq(.25) & bin_summary.arm.isin(cases)])
    figures = [
        ("Fig01_时序保真噪声及原方向", three_panel_figure(gen_summary, GEN_ARMS,
            ("time_B_loss", "noise_ratio_to_parent", "quality_corr_pm_ri_proxy"),
            ("B时序矩偏差", "噪声响应/父模型", "r(PM₂.₅, RI代理)"))),
        ("Fig02_三折固定回归对照", three_panel_figure(primary, cases,
            ("rmse_all", "rmse_pollution", "rmse_clean"),
            ("整体RMSE/(" + UNIT + ")", "PM₂.₅>75 RMSE/(" + UNIT + ")", "PM₂.₅≤75 RMSE/(" + UNIT + ")"),
            count_column="available_seed_count")),
        ("Fig03_主验证期浓度段误差", figure_bins(bin_summary)),
    ]
    sizes = []
    for name, fig in figures:
        fig.savefig(FIGURES / (name + ".png"), dpi=600)
        fig.savefig(FIGURES / (name + ".svg"))
        sizes.append(dict(name=name, width_mm=fig.get_figwidth()/MM, height_mm=fig.get_figheight()/MM))
        plt.close(fig)
    HASHES[str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
    assert all(sha(path) == value for path, value in HASHES.items())
    audit = dict(status="passed", sources_sha256=HASHES, sources_unchanged=True,
        validation_rows=216, valid_prediction_rows=int(metrics.prediction_available.sum()),
        skipped_prediction_rows=int((~metrics.prediction_available).sum()), bin_rows=len(bins),
        planned_three_seed_groups=72, complete_three_seed_groups=int(summary.complete_three_seed.sum()),
        observation_hashes=observation_hashes, all_saved_predictions_recomputed=True,
        selected_predictions_exactly_equal_frozen_source=True,
        primary_contrast="temporal_1 vs same-20-epoch continuation_control",
        primary_predictor="history26_guarded", primary_synthetic_weight=.25,
        paired_percentages_computed_per_seed=True, missing_scores_not_imputed=True,
        no_outer_reselection=True, no_seed_selection=True, B_never_selects=True,
        new_GAN_fits=27, continuation_controls=9, temporal_arms=18,
        original_parent_generators=9, paired_initial_model_and_rng_hashes_verified=True,
        original_constraints_not_weakened=True, no_report_training=True, no_model_loading=True,
        no_old_test_scoring=True, old_incumbents_replaced=False,
        actual_new_regressor_fits=complete["actual_new_regressor_fits"], new_gate_fits=0,
        figures=sizes, raster_dpi=600, font_size_pt=7, axes_linewidth_pt=.5, pdf_written=False)
    (REPORT / "report_integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "report": str(REPORT), "figures": 3,
        "valid_predictions": int(metrics.prediction_available.sum()), "GAN_fits": 27,
        "regressor_fits": complete["actual_new_regressor_fits"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
