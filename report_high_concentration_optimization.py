"""Summarise the frozen high-concentration experiment after all outer runs finish.

No training, model loading, new model selection or old test scoring occurs here.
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
OUT = ROOT / "outputs/high_concentration_optimization_20261014"
REPORT = OUT / "report"
FIGURES = REPORT / "figures"
SEEDS = (42, 2026, 3407)
FOLDS = ("main", "historical_2020", "historical_2021")
FEATURES = ("environment_20", "environment_history_26")
PROFILES = ("real_only", "bootstrap", "original_direction", "natural_reference_sparse")
POLICIES = ("unweighted", "fixed_w2", "guarded", "tail_tradeoff")
FOLD_LABELS = {"main": "主验证期", "historical_2020": "2020验证期", "historical_2021": "2021验证期"}
POLICY_LABELS = {"unweighted": "未加权", "fixed_w2": "固定2倍", "guarded": "训练内选定", "tail_tradeoff": "高值优先"}
METRICS = ("rmse_all", "rmse_pollution", "rmse_gt115", "rmse_gt150", "rmse_clean",
           "bias_all", "bias_pollution", "bias_gt115", "bias_gt150", "bias_clean",
           "mae", "mae_pollution", "mae_gt115", "mae_gt150", "mae_clean",
           "pollution_precision", "pollution_recall", "pollution_f1", "r2",
           "largest_5_error_SSE_fraction")
COUNTS = ("n", "n_pollution", "n_gt115", "n_gt150", "n_clean", "n_train", "n_generated")
KEYS = ("fold", "seed", "feature_set", "augmentation", "policy")
MM = 1/25.4
UNIT = "μg·m⁻³"
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")


def read_json(path):
    HASHES[str(path)] = sha(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(name, data):
    data.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def style():
    plt.rcParams.update({"font.family": ["Times New Roman", "SimSun"], "font.size": 7.,
        "axes.labelsize": 7., "axes.titlesize": 7., "xtick.labelsize": 7., "ytick.labelsize": 7.,
        "axes.linewidth": .5, "lines.linewidth": .65, "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.direction": "in", "ytick.direction": "in",
        "mathtext.fontset": "stix", "legend.fontsize": 7., "legend.frameon": False,
        "svg.fonttype": "path", "axes.unicode_minus": True, "figure.facecolor": "white", "savefig.facecolor": "white"})


def open_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="in", pad=2, width=.5, length=2.5)


def guarded_load():
    complete_path = OUT / "experiment_complete.json"
    if not complete_path.exists():
        return None
    complete = read_json(complete_path)
    if complete.get("completed") is not True:
        return None
    metrics = read_csv(OUT / "outer_validation_metrics.csv")
    bins = read_csv(OUT / "concentration_bin_metrics.csv")
    frozen = read_json(OUT / "inner_selection_frozen.json")
    protocol = read_json(OUT / "protocol_before_training.json")
    fits = read_csv(OUT / "actual_fit_counts.csv")
    assert len(metrics) == 288 and len(bins) == 1440
    assert not metrics.duplicated(list(KEYS)).any()
    assert set(metrics.fold) == set(FOLDS) and set(metrics.seed) == set(SEEDS)
    assert set(metrics.feature_set) == set(FEATURES)
    assert set(metrics.augmentation) == set(PROFILES) and set(metrics.policy) == set(POLICIES)
    assert metrics[list(METRICS)].notna().all().all()
    assert frozen["outer_validation_used_for_selection"] is False
    assert frozen["inner_uses_real_only"] is True
    assert complete["outer_selection_frozen_before_evaluation"] is True
    assert complete["no_test_evaluation"] is True and complete["new_GAN_fits"] == 0
    assert int(fits.actual_new_fits.sum()) == complete["outer_actual_new_fits"]
    for row in metrics.itertuples():
        choice = frozen["decisions"][row.fold][row.feature_set][row.policy]
        assert json.loads(row.spec) == choice["spec"]
        assert row.candidate == choice["spec"]["id"]
    assert metrics.groupby(["fold", "feature_set", "augmentation", "policy"]).seed.nunique().eq(3).all()
    assert metrics.groupby("fold")["n"].nunique().eq(1).all()
    assert metrics.groupby("fold")["n_pollution"].nunique().eq(1).all()
    assert metrics.groupby("fold")["n_gt150"].nunique().eq(1).all()
    assert bins.groupby(list(KEYS))["n"].sum().to_numpy().tolist() == metrics.set_index(list(KEYS)).sort_index()["n"].tolist()
    return metrics, bins, frozen, complete, protocol, fits


def summaries(metrics):
    group = ["fold", "feature_set", "augmentation", "policy"]
    specs = {"seed_count": ("seed", "nunique")}
    for name in COUNTS:
        specs[name] = (name, "first")
    for metric in METRICS:
        specs[metric+"_mean"] = (metric, "mean")
        specs[metric+"_sd"] = (metric, "std")
    result = metrics.groupby(group, as_index=False, sort=False).agg(**specs)
    assert len(result) == 96 and result.seed_count.eq(3).all()
    save("three_seed_summary.csv", result)
    return result


def constraint_qualification(metrics):
    columns = ["fold", "seed", "augmentation", "original_constraint_passed", "reference_constraint_passed"]
    q = metrics[columns].drop_duplicates()
    assert len(q) == 36
    original = q.loc[q.augmentation.eq("original_direction")]
    natural = q.loc[q.augmentation.eq("natural_reference_sparse")]
    assert len(original) == len(natural) == 9
    assert original.original_constraint_passed.eq(True).all()
    assert natural.reference_constraint_passed.eq(True).all()
    # Verify the original/reference fields independently against archived gates.
    old_q = read_csv(ROOT / "outputs/class_consistency_20261013/accepted_quality.csv")
    new_q = read_csv(ROOT / "outputs/natural_reference_20261014/accepted_quality.csv")
    for row in original.itertuples():
        source = old_q.loc[old_q.fold.eq(row.fold) & old_q.seed.eq(row.seed) &
                          old_q.profile.eq("class_and_moments") & old_q.checkpoint_strategy.eq("final")]
        assert len(source) == 1 and bool(source.iloc[0].passed) == row.original_constraint_passed
    for row in natural.itertuples():
        source = new_q.loc[new_q.fold.eq(row.fold) & new_q.seed.eq(row.seed) &
                          new_q.profile.eq("natural_reference_ri_sparse_means") & new_q.checkpoint_strategy.eq("final")]
        assert len(source) == 1
        assert bool(source.iloc[0].original_physics_passed) == row.original_constraint_passed
        assert bool(source.iloc[0].reference_constraint_passed) == row.reference_constraint_passed
    save("reused_generator_original_and_reference_qualification.csv", q)
    counts = {"original_direction_original_gate_pass": int(original.original_constraint_passed.eq(True).sum()),
              "original_direction_runs": 9,
              "natural_reference_original_gate_pass": int(natural.original_constraint_passed.eq(True).sum()),
              "natural_reference_reference_gate_pass": int(natural.reference_constraint_passed.eq(True).sum()),
              "natural_reference_runs": 9}
    return counts


def paired(before, after, pair_keys, contrast):
    """Within-seed changes; no ratio of across-seed means."""
    match = after.merge(before, on=pair_keys, suffixes=("_after", "_before"), validate="one_to_one")
    rows = []
    for row in match.to_dict("records"):
        assert row["n_after"] == row["n_before"] and row["n_pollution_after"] == row["n_pollution_before"]
        record = {"contrast": contrast, **{k: row[k] for k in pair_keys}}
        for metric in METRICS:
            a, b = row[metric+"_after"], row[metric+"_before"]
            record[metric+"_before"], record[metric+"_after"] = b, a
            record[metric+"_difference"] = a-b
            if metric.startswith(("rmse", "mae")):
                record[metric+"_change_pct"] = 100.*(a-b)/b
            if metric.startswith("bias"):
                record[metric+"_absolute_bias_change_pct"] = 100.*(abs(a)-abs(b))/max(abs(b), 1e-8)
        rows.append(record)
    return pd.DataFrame(rows)


def paired_summary(rows):
    id_cols = [x for x in rows.columns if x in ("contrast", "fold", "feature_set", "augmentation", "policy")]
    value_cols = [c for c in rows.columns if c.endswith(("_difference", "_change_pct"))]
    specs = {"seed_count": ("seed", "nunique")}
    for column in value_cols:
        specs[column+"_mean"] = (column, "mean")
        specs[column+"_sd"] = (column, "std")
    result = rows.groupby(id_cols, as_index=False, sort=False).agg(**specs)
    assert result.seed_count.eq(3).all()
    return result


def contribution_tables(metrics):
    # Real learners/augmentation match within each contrast; features or policy
    # change only as explicitly named.  No contrast is chosen by outer results.
    weight_rows = []
    for features in FEATURES:
        base = metrics.loc[metrics.feature_set.eq(features) & metrics.policy.eq("unweighted")].drop(columns="policy")
        for policy in POLICIES[1:]:
            later = metrics.loc[metrics.feature_set.eq(features) & metrics.policy.eq(policy)].copy()
            later = later.drop(columns="policy")
            pair = paired(base, later, ["fold", "seed", "feature_set", "augmentation"], "policy_"+policy+"_vs_same_input_unweighted")
            pair["policy"] = policy
            weight_rows.append(pair)
    weights = pd.concat(weight_rows, ignore_index=True)
    history_rows = []
    env_base = metrics.loc[metrics.feature_set.eq("environment_20") & metrics.policy.eq("unweighted")].drop(columns=["feature_set", "policy"])
    for policy in POLICIES:
        history = metrics.loc[metrics.feature_set.eq("environment_history_26") & metrics.policy.eq(policy)].drop(columns=["feature_set", "policy"])
        pair = paired(env_base, history, ["fold", "seed", "augmentation"], "history26_"+policy+"_vs_environment20_unweighted")
        pair["policy"] = policy
        history_rows.append(pair)
    history = pd.concat(history_rows, ignore_index=True)
    gan_rows = []
    for features in FEATURES:
        for policy in POLICIES:
            for reference in ("real_only", "bootstrap"):
                before = metrics.loc[metrics.feature_set.eq(features) & metrics.policy.eq(policy) & metrics.augmentation.eq(reference)].drop(columns="augmentation")
                for augmentation in ("original_direction", "natural_reference_sparse"):
                    after = metrics.loc[metrics.feature_set.eq(features) & metrics.policy.eq(policy) & metrics.augmentation.eq(augmentation)].drop(columns="augmentation")
                    pair = paired(before, after, ["fold", "seed", "feature_set", "policy"], augmentation+"_vs_"+reference)
                    pair["augmentation"] = augmentation
                    gan_rows.append(pair)
    gan = pd.concat(gan_rows, ignore_index=True)
    for name, data in [("policy_effect_same_inputs", weights), ("history_vs_environment20", history), ("gan_effect_matched_inputs_policy", gan)]:
        save(name+"_per_seed.csv", data)
        save(name+"_summary.csv", paired_summary(data))
    return weights, history, gan


def specific_case_changes(metrics):
    cases = [("history_unweighted", "environment_history_26", "real_only", "unweighted", "历史26·未加权"),
             ("history_weighted_real", "environment_history_26", "real_only", "guarded", "历史26·训练内选定"),
             ("history_bootstrap", "environment_history_26", "bootstrap", "guarded", "历史26·配额重采样"),
             ("history_original_gan", "environment_history_26", "original_direction", "guarded", "历史26·原方向GAN"),
             ("history_natural_gan", "environment_history_26", "natural_reference_sparse", "guarded", "历史26·自然RI稀疏GAN")]
    baseline = metrics.loc[metrics.feature_set.eq("environment_20") & metrics.augmentation.eq("real_only") & metrics.policy.eq("unweighted")]
    records = []
    for code, feature, augmentation, policy, label in cases:
        selected = metrics.loc[metrics.feature_set.eq(feature) & metrics.augmentation.eq(augmentation) & metrics.policy.eq(policy)]
        merge = selected.merge(baseline, on=["fold", "seed"], suffixes=("_after", "_before"), validate="one_to_one")
        for r in merge.itertuples():
            for metric in ("rmse_all", "rmse_pollution", "rmse_clean"):
                a, b = getattr(r, metric+"_after"), getattr(r, metric+"_before")
                records.append({"fold": r.fold, "seed": r.seed, "case": code, "label": label, "metric": metric, "change_pct": 100.*(a-b)/b})
    perseed = pd.DataFrame(records)
    summary = perseed.groupby(["fold", "case", "label", "metric"], as_index=False, sort=False).change_pct.agg(mean="mean", sd="std", seed_count="count")
    save("figure_history_context_per_seed.csv", perseed)
    save("figure_history_context_summary.csv", summary)
    return cases, summary


def fig_environment_policy(summary):
    fig, axes = plt.subplots(2, 2, figsize=(160*MM, 140*MM))
    fig.subplots_adjust(left=.12, right=.97, bottom=.105, top=.975, wspace=.30, hspace=.30)
    actual = (axes[0, 0], axes[0, 1], axes[1, 0])
    selected = summary.loc[summary.feature_set.eq("environment_20") & summary.augmentation.eq("real_only")]
    markers = ("o", "s", "^", "D")
    offsets = (-.15, -.05, .05, .15)
    for i, (ax, metric, ylabel) in enumerate(zip(actual, ("rmse_all", "rmse_pollution", "bias_pollution"),
                                              ("整体RMSE/("+UNIT+")", "PM₂.₅>75 RMSE/("+UNIT+")", "PM₂.₅>75平均偏差/("+UNIT+")"))):
        for policy, marker, offset in zip(POLICIES, markers, offsets):
            s = selected.loc[selected.policy.eq(policy)].set_index("fold").loc[list(FOLDS)]
            ax.errorbar(np.arange(3)+offset, s[metric+"_mean"], yerr=s[metric+"_sd"],
                        fmt=marker, color="black", markerfacecolor="white", markersize=3.2, markeredgewidth=.5,
                        capsize=1.5, capthick=.5, elinewidth=.5)
        values = selected[metric+"_mean"]
        deviations = selected[metric+"_sd"]
        if metric.startswith("rmse"):
            hi = max(values + deviations)
            ax.set_ylim(0, np.ceil(hi/10)*10)
        else:
            lo, hi = min(values-deviations), max(values+deviations)
            ax.set_ylim(np.floor(min(lo, -5)/10)*10, np.ceil(max(hi, 0)/10)*10+3)
            ax.axhline(0, color="black", lw=.5, ls=(0, (4, 3)))
        ax.set_xlim(-.40, 2.4)
        ax.set_xticks(np.arange(3), ["主验证", "2020", "2021"])
        ax.set_ylabel(ylabel, labelpad=3)
        ax.text(.04, .90 if metric.startswith("bias") else .97, chr(97+i)+".", transform=ax.transAxes, va="top")
        open_axes(ax)
    axes[1, 1].set_axis_off()
    handles = [Line2D([], [], color="black", marker=m, markerfacecolor="white", linestyle="none",
                      markersize=3.2, markeredgewidth=.5, label=POLICY_LABELS[p]) for p, m in zip(POLICIES, markers)]
    axes[1, 1].legend(handles=handles, loc="center", handlelength=2., labelspacing=.65)
    return fig


def fig_history_context(cases, summary):
    fig, axes = plt.subplots(2, 2, figsize=(160*MM, 140*MM))
    fig.subplots_adjust(left=.12, right=.97, bottom=.105, top=.975, wspace=.30, hspace=.30)
    actual = (axes[0, 0], axes[0, 1], axes[1, 0])
    markers = ("o", "s", "^", "D", "v")
    offsets = np.linspace(-.17, .17, 5)
    for i, (ax, metric, label) in enumerate(zip(actual, ("rmse_all", "rmse_pollution", "rmse_clean"),
                                             ("整体RMSE变化/%", "PM₂.₅>75 RMSE变化/%", "PM₂.₅≤75 RMSE变化/%"))):
        part = summary.loc[summary.metric.eq(metric)]
        for case, marker, offset in zip(cases, markers, offsets):
            s = part.loc[part.case.eq(case[0])].set_index("fold").loc[list(FOLDS)]
            ax.errorbar(np.arange(3)+offset, s["mean"], yerr=s["sd"], fmt=marker, color="black",
                        markerfacecolor="white", markersize=3.2, markeredgewidth=.5, capsize=1.5,
                        capthick=.5, elinewidth=.5)
        lo, hi = min(part["mean"]-part["sd"]), max(part["mean"]+part["sd"])
        radius = max(abs(lo), abs(hi), 1.)*1.15
        ax.set_ylim(-radius, radius)
        ax.axhline(0, color="black", lw=.5, ls=(0, (4, 3)))
        ax.set_xlim(-.40, 2.4)
        ax.set_xticks(np.arange(3), ["主验证", "2020", "2021"])
        ax.set_ylabel(label, labelpad=3)
        ax.text(.04, .97, chr(97+i)+".", transform=ax.transAxes, va="top")
        open_axes(ax)
    axes[1, 1].set_axis_off()
    handles = [Line2D([], [], color="black", marker=m, markerfacecolor="white", linestyle="none",
                      markeredgewidth=.5, markersize=3.2, label=c[4]) for c, m in zip(cases, markers)]
    axes[1, 1].legend(handles=handles, loc="center", handlelength=1.8, handletextpad=.55, labelspacing=.65)
    return fig


def fig_concentration_main(bins):
    selections = [("environment_20", "real_only", "unweighted", "环境20·未加权"),
                  ("environment_history_26", "real_only", "guarded", "历史26·训练内选定"),
                  ("environment_history_26", "bootstrap", "guarded", "历史26·配额重采样"),
                  ("environment_history_26", "original_direction", "guarded", "历史26·原方向GAN"),
                  ("environment_history_26", "natural_reference_sparse", "guarded", "历史26·自然RI稀疏GAN")]
    selected = bins.loc[bins.fold.eq("main")]
    grouped = selected.groupby(["feature_set", "augmentation", "policy", "bin_index"], as_index=False).agg(
        n=("n", "first"), seed_count=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        bias_mean=("bias", "mean"), bias_sd=("bias", "std"))
    save("figure_main_bin_summary.csv", grouped)
    fig = plt.figure(figsize=(160*MM, 159*MM))
    axes = [fig.add_axes([.10, .55, .87, .435]), fig.add_axes([.10, .075, .87, .43])]
    parts = [grouped.loc[grouped.feature_set.eq(f) & grouped.augmentation.eq(a) & grouped.policy.eq(p)].sort_values("bin_index") for f, a, p, _ in selections]
    count = parts[0].n.to_numpy()
    assert all(np.array_equal(p.n, count) and p.seed_count.eq(3).all() for p in parts)
    ymax = max((p.rmse_mean+p.rmse_sd).max() for p in parts)
    ymin = min((p.bias_mean-p.bias_sd).min() for p in parts)
    biasmax = max((p.bias_mean+p.bias_sd).max() for p in parts)
    markers = ("o", "s", "^", "D", "v")
    linestyles = ("-", "--", ":", "-.", (0, (6, 2, 1, 2)))
    offsets = np.linspace(-.055, .055, 5)
    x = np.arange(5)
    for i, metric in enumerate(("rmse", "bias")):
        ax = axes[i]
        for part, (_, _, _, label), marker, linestyle, offset in zip(parts, selections, markers, linestyles, offsets):
            ax.errorbar(x+offset, part[metric+"_mean"], yerr=part[metric+"_sd"],
                        marker=marker, color="black", markerfacecolor="white", markeredgewidth=.5,
                        markersize=3.1, lw=.65, ls=linestyle, capsize=1.4, elinewidth=.5, capthick=.5, label=label)
        ax.set_xlim(-.42, 4.42)
        ax.set_xticks(x, ["≤35", "(35,75]", "(75,115]", "(115,150]", ">150"])
        ax.set_xlabel("观测浓度区间/("+UNIT+")", labelpad=3)
        ax.text(.025, .975, chr(97+i)+".", transform=ax.transAxes, va="top")
        ax.set_ylabel(("RMSE" if metric == "rmse" else "平均偏差")+"/("+UNIT+")", labelpad=3)
        open_axes(ax)
        if metric == "rmse":
            ax.set_ylim(0, np.ceil(ymax/25)*25+10)
            for xpos, n in zip(x, count):
                ax.text(xpos, .94, f"$n$={n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
            handles = [Line2D([], [], color="black", ls=ls, marker=m, markerfacecolor="white", markersize=3.1,
                              markeredgewidth=.5, lw=.65, label=s[3]) for s, m, ls in zip(selections, markers, linestyles)]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(.03, .80), handlelength=2.4, labelspacing=.45, borderpad=0)
        else:
            ax.set_ylim(np.floor(ymin/25)*25-5, max(15, np.ceil(biasmax/10)*10+5))
            ax.axhline(0, lw=.5, color="black", ls=(0, (4, 3)))
    return fig


def peak_case(metrics):
    rows = []
    cohort = None
    for row in metrics.loc[metrics.fold.eq("main")].itertuples():
        path = OUT / f"fold_main/seed_{row.seed}/{row.feature_set}/{row.augmentation}/{row.policy}/predictions.csv"
        pred = read_csv(path)
        observed = pred[["date", "observed_pm25"]]
        if cohort is None:
            cohort = observed.copy()
        else:
            pd.testing.assert_frame_equal(observed, cohort, check_exact=True)
        case = pred.loc[pred.date.eq("2023-01-10")]
        assert len(case) == 1 and float(case.iloc[0].observed_pm25) == 231.2
        c = case.iloc[0]
        rows.append({"fold": row.fold, "seed": row.seed, "feature_set": row.feature_set,
                     "augmentation": row.augmentation, "policy": row.policy, "candidate": row.candidate,
                     "observed_pm25": c.observed_pm25, "predicted_pm25": c.predicted_pm25,
                     "bias": c.predicted_pm25-c.observed_pm25, "gate_probability": c.gate_probability,
                     "mixing_fraction": c.mixing_fraction})
    table = pd.DataFrame(rows)
    save("peak_20230110_all_runs.csv", table)
    return table


def markdown(summary, frozen, complete, fits, metrics, peak, qualification):
    columns = ["fold", "feature_set", "augmentation", "policy", "rmse_all_mean", "rmse_pollution_mean",
               "rmse_gt115_mean", "rmse_gt150_mean", "bias_pollution_mean", "rmse_clean_mean",
               "pollution_precision_mean", "pollution_recall_mean"]
    # Fixed report order is declared here, independent of values in outer results.
    order = {name: i for i, name in enumerate(FOLDS)}
    summary = summary.copy()
    summary["_fold"] = summary.fold.map(order)
    selections = []
    for fold in FOLDS:
        for feature in FEATURES:
            for policy in POLICIES:
                c = frozen["decisions"][fold][feature][policy]
                selections.append({"fold": fold, "feature_set": feature, "policy": policy, "candidate": c["spec"]["id"],
                                   "fallback": c.get("fallback_to_baseline", False), "inner_years": str(c.get("inner_years", []))})
    save("frozen_inner_choices.csv", pd.DataFrame(selections))
    inner_events = []
    progress = OUT / "progress.jsonl"
    if progress.exists():
        HASHES[str(progress)] = sha(progress)
        inner_events = [json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines()
                        if line.strip() and json.loads(line).get("event") == "inner_complete"]
    inner_fits = sum(int(e["actual_model_fits"]) for e in inner_events)
    inner_count = len(inner_events)
    real20 = summary.loc[summary.feature_set.eq("environment_20") & summary.augmentation.eq("real_only")].sort_values(["_fold", "policy"])
    history = summary.loc[summary.feature_set.eq("environment_history_26")].sort_values(["_fold", "augmentation", "policy"])
    primary = summary.loc[(summary.feature_set.eq("environment_history_26") & summary.policy.eq("guarded")) |
                          (summary.feature_set.eq("environment_20") & summary.augmentation.eq("real_only") & summary.policy.eq("unweighted"))].sort_values(["_fold", "feature_set", "augmentation"])
    main_peak = peak.loc[peak.seed.eq(42) & ((peak.feature_set.eq("environment_20") & peak.policy.eq("unweighted") & peak.augmentation.eq("real_only")) |
                            (peak.feature_set.eq("environment_history_26") & peak.policy.eq("guarded")))].copy()
    text = [f"本轮复用了18套固定第100轮GAN样本，未训练新GAN。内层完成块{inner_count}个，已记录拟合{inner_fits}次；外层新增拟合{complete['outer_actual_new_fits']}次，保存288组配置结果。HGB及门控分类器的复用已单独计数。", "",
            "以下方案在训练范围内的两个年度内层验证中分别确定，未按本轮外层结果挑选方案或种子。`fixed_w2`为预先固定的2倍污染日权重；`guarded`和`tail_tradeoff`的具体权重/混合/门控配置见frozen_inner_choices.csv。", "",
            "环境20、仅真实数据：", "", real20[columns].round(3).to_markdown(index=False), "",
            "历史26及同policy增强对照（完整4种policy）：", "", history[columns].round(3).to_markdown(index=False), "",
            "固定展示的训练内选定方案：", "", primary[columns].round(3).to_markdown(index=False), "",
            "2023-01-10，主验证期种子42，观测231.2 μg·m⁻³：", "", main_peak[["feature_set", "augmentation", "policy", "candidate", "predicted_pm25", "bias"]].round(3).to_markdown(index=False), "",
            "历史特征贡献以相同增强方案的history26未加权对environment20未加权为准；加权贡献以相同输入、相同增强方案对未加权为准；GAN贡献以相同history26和相同policy对配额重采样为准。三类配对结果分别保存在CSV中，不能把history26的整体变化全部归因于GAN。", "",
            f"复用生成数据的资格：原方向分支原门槛通过{qualification['original_direction_original_gate_pass']}/9；自然RI稀疏分支自然参考门槛通过{qualification['natural_reference_reference_gate_pass']}/9，但原方向门槛仅通过{qualification['natural_reference_original_gate_pass']}/9。两种约束不可混称为同一原专利资格。", "",
            "误差线为三个种子间样本标准差，不是置信区间。未增强HGB及门控基准为确定性拟合复用，零标准差不代表三个独立基准实验。>150日期主/2020/2021分别只有3/2/7天；须同时检查≤75日期的误差和污染识别precision/recall，不能仅看尾部RMSE。", "",
            "历史26使用t−1及更早的真实观测，验证按可获得前日实测值的滚动方式进行，不是闭环或递归多日预测。当前是同日浓度估计；原有验证期已参与多轮探索，本轮内层选择隔离不等于获得新的独立盲测。物化资格属于复用生成样本的原方向/自然参考门槛，不说明预测误差已经满足物理化学机理。"]
    (REPORT / "本轮结果.md").write_text("\n".join(text), encoding="utf-8")
    short_rows = []
    for fold in FOLDS:
        before = summary.loc[summary.fold.eq(fold) & summary.feature_set.eq("environment_20") &
                             summary.augmentation.eq("real_only") & summary.policy.eq("unweighted")].iloc[0]
        history_unit = summary.loc[summary.fold.eq(fold) & summary.feature_set.eq("environment_history_26") &
                                   summary.augmentation.eq("real_only") & summary.policy.eq("unweighted")].iloc[0]
        after = summary.loc[summary.fold.eq(fold) & summary.feature_set.eq("environment_history_26") &
                            summary.augmentation.eq("real_only") & summary.policy.eq("guarded")].iloc[0]
        short_rows.append({"验证期": FOLD_LABELS[fold], "原环境20整体": before.rmse_all_mean,
                           "历史26加权整体": after.rmse_all_mean, "原污染日": before.rmse_pollution_mean,
                           "历史26加权污染日": after.rmse_pollution_mean, "污染日偏差": after.bias_pollution_mean,
                           "≤75误差对历史26未加权变化%": 100*(after.rmse_clean_mean/history_unit.rmse_clean_mean-1)})
    short = pd.DataFrame(short_rows)
    peak_primary = main_peak.loc[main_peak.feature_set.eq("environment_history_26") & main_peak.augmentation.eq("real_only")].iloc[0]
    original_peak_before = peak.loc[peak.seed.eq(42) & peak.feature_set.eq("environment_20") & peak.augmentation.eq("original_direction") & peak.policy.eq("unweighted")].iloc[0]
    original_peak_after = peak.loc[peak.seed.eq(42) & peak.feature_set.eq("environment_history_26") & peak.augmentation.eq("original_direction") & peak.policy.eq("guarded")].iloc[0]
    original_extension = []
    for fold in FOLDS:
        before = summary.loc[summary.fold.eq(fold) & summary.feature_set.eq("environment_20") & summary.augmentation.eq("original_direction") & summary.policy.eq("unweighted")].iloc[0]
        after = summary.loc[summary.fold.eq(fold) & summary.feature_set.eq("environment_history_26") & summary.augmentation.eq("original_direction") & summary.policy.eq("guarded")].iloc[0]
        assert after.rmse_all_mean < before.rmse_all_mean and after.rmse_pollution_mean < before.rmse_pollution_mean
        original_extension.append({"fold": fold, "overall_before": before.rmse_all_mean, "overall_after": after.rmse_all_mean,
                                   "pollution_before": before.rmse_pollution_mean, "pollution_after": after.rmse_pollution_mean,
                                   "gt150_before": before.rmse_gt150_mean, "gt150_after": after.rmse_gt150_mean,
                                   "n_gt150": after.n_gt150})
    original_extension = pd.DataFrame(original_extension)
    save("original_gan_history_weight_extension.csv", original_extension)
    historical_counterexample = original_extension.loc[original_extension.fold.eq("historical_2020")].iloc[0]
    concise = [f"本轮完成{inner_fits}次内层拟合、{complete['outer_actual_new_fits']}次外层拟合，复用18套原GAN，未训练新GAN。具体方案由真实训练范围内的时间验证确定；三个种子全部报告，没有按外层挑最好结果。", "",
               short.round(2).to_markdown(index=False), "",
               "原方向GAN＋环境20未加权到原方向GAN＋历史26训练内方案，三折整体和污染日RMSE都下降。配对对照显示主要提升来自前期PM₂.₅信息及高值学习；两个GAN相对同输入、同policy的配额重采样都没有三折一致的污染日收益，不能把整体提升归因于GAN。", "",
               f"极端日仍未解决：2023-01-10观测231.2，主种子42原方向GAN估计仅从{original_peak_before.predicted_pm25:.2f}升至{original_peak_after.predicted_pm25:.2f}。2020折原方向GAN的>150 RMSE从{historical_counterexample.gt150_before:.2f}升至{historical_counterexample.gt150_after:.2f}，该区间仅2天。加权还增加了≤75日期相对历史26未加权的误差；2020折增加约{short.iloc[1]['≤75误差对历史26未加权变化%']:.1f}%。内层约束不保证外层成本相同。", "",
               f"原方向门槛9/9通过；自然RI稀疏门槛9/9通过，但该分支原方向门槛仅{qualification['natural_reference_original_gate_pass']}/9通过。历史26使用前日及更早已测浓度滚动更新，非闭环多日预测；已有验证期已被反复使用，仍是探索性结果。"]
    (REPORT / "简短汇报.md").write_text("\n".join(concise), encoding="utf-8")
    return {"inner_completed_blocks": inner_count, "recorded_inner_actual_fits": inner_fits,
            "outer_actual_new_fits": int(complete["outer_actual_new_fits"]), "new_GAN_fits": 0,
            "saved_outer_configuration_rows": 288}


def main():
    loaded = guarded_load()
    if loaded is None:
        print(json.dumps({"status": "awaiting_experiment_complete", "guard": "experiment_complete.json plus 288 unique result rows and 1440 bin rows", "partial_results_published": False}))
        return
    metrics, bins, frozen, complete, protocol, fits = loaded
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = summaries(metrics)
    qualification = constraint_qualification(metrics)
    contribution_tables(metrics)
    cases, context = specific_case_changes(metrics)
    peak = peak_case(metrics)
    fitcounts = markdown(summary, frozen, complete, fits, metrics, peak, qualification)
    style()
    figures = [("Fig01_环境20加权学习", fig_environment_policy(summary)),
               ("Fig02_历史特征与增强对照", fig_history_context(cases, context)),
               ("Fig03_主验证浓度段误差", fig_concentration_main(bins))]
    for name, fig in figures:
        fig.savefig(FIGURES / (name+".png"), dpi=600)
        fig.savefig(FIGURES / (name+".svg"))
        plt.close(fig)
    assert all(sha(p) == h for p, h in HASHES.items())
    audit = {"status": "passed", "sources_sha256": HASHES, "source_files_unchanged": True,
             "metrics_rows": 288, "bin_rows": 1440, "summary_groups": 96,
             "every_summary_has_three_saved_seeds": True, "paired_percentages_calculated_within_seed": True,
             "fixed_primary_plot_policy": "guarded selected by frozen real-only inner validation",
             "no_outer_selection": True, "no_seed_selection": True, "no_training": True,
             "no_old_test_scoring": True, "no_model_loading": True,
             "fit_counts": fitcounts, "figure_fonts": ["SimSun", "Times New Roman", "STIX"],
             "reused_generator_qualification": qualification,
             "figure_font_size_pt": 7, "axis_linewidth_pt": .5, "data_linewidth_pt": .65,
             "figure_monochrome": True, "pdf_written": False}
    (REPORT / "report_integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "report": str(REPORT), "figures": 3, **fitcounts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
