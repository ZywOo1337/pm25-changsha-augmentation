"""Fixed-policy report of the peak process experiment; no fits or model selection."""
from pathlib import Path
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_high_concentration_optimization as previous_report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/peak_followup_20261014"
REPORT = OUT / "report"
FIGURES = REPORT / "figures"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
PROFILES = ("real_only", "bootstrap", "original_direction")
ABLATIONS = ("history26_level_ablation", "history26_delta_ablation", "process38_level_ablation", "process38_delta_ablation")
POLICIES = ("incumbent", *ABLATIONS, "guarded", "peak_tradeoff")
KEYS = ("fold", "seed", "augmentation", "policy")
METRICS = previous_report.METRICS
COUNTS = previous_report.COUNTS
FOLD_LABELS = {"main": "主验证期", "historical_2020": "2020验证期", "historical_2021": "2021验证期"}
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


def load_complete():
    path = OUT / "experiment_complete.json"
    if not path.exists():
        return None
    complete = read_json(path)
    if complete.get("completed") is not True:
        return None
    metrics = read_csv(OUT / "outer_metrics.csv")
    bins = read_csv(OUT / "concentration_bin_metrics.csv")
    frozen = read_json(OUT / "inner_selection_frozen.json")
    protocol = read_json(OUT / "protocol_before_training.json")
    inner_counts = read_csv(OUT / "inner_fit_counts.csv")
    outer_counts = read_csv(OUT / "outer_fit_counts.csv")
    assert len(metrics) == 189 and len(bins) == 945
    assert not metrics.duplicated(list(KEYS)).any()
    assert set(metrics.fold) == set(FOLDS) and set(metrics.seed) == set(SEEDS)
    assert set(metrics.augmentation) == set(PROFILES) and set(metrics.policy) == set(POLICIES)
    assert metrics[list(METRICS)].notna().all().all()
    assert frozen["no_outer_selection"] and frozen["real_only"]
    assert complete["new_GAN_fits"] == 0 and complete["reused_original_generators"] == 9
    assert complete["no_test_scoring"] and complete["not_a_new_blind_test"]
    assert int(outer_counts.actual_new_fits.sum()) == complete["outer_new_fits"]
    assert int(inner_counts.new_models.sum()+inner_counts.incumbent_models.sum()) == complete["inner_fits"]
    assert metrics.groupby(["fold", "augmentation", "policy"]).seed.nunique().eq(3).all()
    assert metrics.groupby("fold")["n"].nunique().eq(1).all()
    assert metrics.groupby("fold")["n_gt150"].nunique().eq(1).all()
    bin_n = bins.groupby(list(KEYS))["n"].sum()
    pd.testing.assert_series_equal(bin_n, metrics.set_index(list(KEYS)).sort_index()["n"], check_names=False)
    for row in metrics.itertuples():
        spec = json.loads(row.spec)
        if row.policy in ("guarded", "peak_tradeoff"):
            assert spec == frozen["decisions"][row.fold][row.policy]["spec"]
        elif row.policy in ABLATIONS:
            features, target = row.policy.split("_")[:2]
            assert spec["features"] == features and spec["target"] == target
            assert spec["min_samples_leaf"] == 20 and spec["scheme"] == "unit" and spec["alpha"] == 1.
        else:
            assert spec["candidate"] == "incumbent"
    qualification = metrics.loc[metrics.augmentation.eq("original_direction"),
                                ["fold", "seed", "original_constraint_passed"]].drop_duplicates()
    assert len(qualification) == 9 and qualification.original_constraint_passed.eq(True).all()
    old_quality = read_csv(ROOT / "outputs/class_consistency_20261013/accepted_quality.csv")
    for r in qualification.itertuples():
        q = old_quality.loc[old_quality.fold.eq(r.fold) & old_quality.seed.eq(r.seed) &
                            old_quality.profile.eq("class_and_moments") & old_quality.checkpoint_strategy.eq("final")]
        assert len(q) == 1 and bool(q.iloc[0].passed)
    return metrics, bins, frozen, protocol, complete, qualification


def aggregate(metrics):
    specs = {"seed_count": ("seed", "nunique")}
    for count in COUNTS:
        specs[count] = (count, "first")
    for name in METRICS:
        specs[name+"_mean"] = (name, "mean")
        specs[name+"_sd"] = (name, "std")
    summary = metrics.groupby(["fold", "augmentation", "policy"], as_index=False, sort=False).agg(**specs)
    assert len(summary) == 63 and summary.seed_count.eq(3).all()
    save("three_seed_mean_sd.csv", summary)
    return summary


def pair_rows(before, after, pair_keys, contrast):
    merged = after.merge(before, on=pair_keys, suffixes=("_after", "_before"), validate="one_to_one")
    rows = []
    for r in merged.to_dict("records"):
        assert r["n_after"] == r["n_before"] and r["n_gt150_after"] == r["n_gt150_before"]
        d = {"contrast": contrast, **{k: r[k] for k in pair_keys}}
        for metric in METRICS:
            before_value, after_value = r[metric+"_before"], r[metric+"_after"]
            d[metric+"_before"], d[metric+"_after"] = before_value, after_value
            d[metric+"_difference"] = after_value-before_value
            if metric.startswith(("rmse", "mae")):
                d[metric+"_change_pct"] = 100*(after_value-before_value)/before_value
            if metric.startswith("bias"):
                d[metric+"_absolute_bias_change_pct"] = 100*(abs(after_value)-abs(before_value))/max(abs(before_value), 1e-8)
        rows.append(d)
    return pd.DataFrame(rows)


def paired_summary(data):
    group = [c for c in data if c in ("contrast", "fold", "augmentation", "policy")]
    specs = {"seed_count": ("seed", "nunique")}
    for c in data:
        if c.endswith(("_difference", "_change_pct")):
            specs[c+"_mean"] = (c, "mean")
            specs[c+"_sd"] = (c, "std")
    summary = data.groupby(group, as_index=False, sort=False).agg(**specs)
    assert summary.seed_count.eq(3).all()
    return summary


def contrasts(metrics):
    incumbent = metrics.loc[metrics.policy.eq("incumbent")].drop(columns="policy")
    chosen = []
    for policy in ("guarded", "peak_tradeoff"):
        after = metrics.loc[metrics.policy.eq(policy)].drop(columns="policy")
        matched = pair_rows(incumbent, after, ["fold", "seed", "augmentation"], policy+"_vs_same_augmentation_incumbent")
        matched["policy"] = policy
        chosen.append(matched)
    chosen = pd.concat(chosen, ignore_index=True)
    ablation_pairs = [("history26_level_ablation", "process38_level_ablation", "process_inputs_with_level_target"),
                      ("history26_delta_ablation", "process38_delta_ablation", "process_inputs_with_delta_target"),
                      ("history26_level_ablation", "history26_delta_ablation", "delta_target_with_history26"),
                      ("process38_level_ablation", "process38_delta_ablation", "delta_target_with_process38")]
    ablation = []
    for before_policy, after_policy, name in ablation_pairs:
        before = metrics.loc[metrics.policy.eq(before_policy)].drop(columns="policy")
        after = metrics.loc[metrics.policy.eq(after_policy)].drop(columns="policy")
        ablation.append(pair_rows(before, after, ["fold", "seed", "augmentation"], name))
    ablation = pd.concat(ablation, ignore_index=True)
    augmentation = []
    for policy in POLICIES:
        after = metrics.loc[metrics.policy.eq(policy) & metrics.augmentation.eq("original_direction")].drop(columns="augmentation")
        for reference in ("bootstrap", "real_only"):
            before = metrics.loc[metrics.policy.eq(policy) & metrics.augmentation.eq(reference)].drop(columns="augmentation")
            augmentation.append(pair_rows(before, after, ["fold", "seed", "policy"], "original_GAN_vs_"+reference))
    augmentation = pd.concat(augmentation, ignore_index=True)
    for name, frame in [("frozen_policies_vs_incumbent", chosen), ("fixed_four_ablation_contrasts", ablation),
                        ("GAN_matched_policy_contrasts", augmentation)]:
        save(name+"_per_seed.csv", frame)
        save(name+"_mean_sd.csv", paired_summary(frame))
    return chosen, ablation, augmentation


def peak_cases(metrics):
    rows = []
    canonical = None
    for r in metrics.loc[metrics.fold.eq("main")].itertuples():
        path = OUT / f"fold_main/seed_{r.seed}/{r.augmentation}/{r.policy}/predictions.csv"
        prediction = read_csv(path)
        observed = prediction[["date", "observed_pm25"]]
        if canonical is None:
            canonical = observed.copy()
        else:
            pd.testing.assert_frame_equal(observed, canonical, check_exact=True)
        case = prediction.loc[prediction.date.eq("2023-01-10")]
        assert len(case) == 1 and float(case.iloc[0].observed_pm25) == 231.2
        c = case.iloc[0]
        rows.append({"fold": r.fold, "seed": r.seed, "augmentation": r.augmentation, "policy": r.policy,
                     "candidate": r.candidate, "observed_pm25": c.observed_pm25,
                     "predicted_pm25": c.predicted_pm25, "incumbent_prediction": c.incumbent_prediction,
                     "learner_level_prediction": c.learner_level_prediction, "previous_observed_pm25": c.previous_observed_pm25,
                     "bias": c.predicted_pm25-c.observed_pm25})
    result = pd.DataFrame(rows)
    save("peak_20230110_all_runs.csv", result)
    return result


def figure_comparison(summary):
    fig, axes = plt.subplots(2, 2, figsize=(160*MM, 140*MM))
    fig.subplots_adjust(left=.12, right=.97, bottom=.105, top=.975, wspace=.30, hspace=.30)
    cases = [("original_direction", "incumbent", "上轮·原方向GAN"),
             ("real_only", "guarded", "本轮·未增强"), ("bootstrap", "guarded", "本轮·配额重采样"),
             ("original_direction", "guarded", "本轮·原方向GAN")]
    markers = ("o", "s", "^", "D")
    offsets = (-.15, -.05, .05, .15)
    actual = (axes[0, 0], axes[0, 1], axes[1, 0])
    for i, (ax, metric, ylabel) in enumerate(zip(actual, ("rmse_all", "rmse_pollution", "bias_pollution"),
                                               ("整体RMSE/("+UNIT+")", "PM₂.₅>75 RMSE/("+UNIT+")", "PM₂.₅>75平均偏差/("+UNIT+")"))):
        values, deviations = [], []
        for (augmentation, policy, _), marker, offset in zip(cases, markers, offsets):
            s = summary.loc[summary.augmentation.eq(augmentation) & summary.policy.eq(policy)].set_index("fold").loc[list(FOLDS)]
            values.extend(s[metric+"_mean"])
            deviations.extend(s[metric+"_sd"])
            ax.errorbar(np.arange(3)+offset, s[metric+"_mean"], yerr=s[metric+"_sd"], fmt=marker,
                        color="black", markersize=3.2, markerfacecolor="white", markeredgewidth=.5,
                        capsize=1.5, capthick=.5, elinewidth=.5)
        values, deviations = np.array(values), np.array(deviations)
        if metric.startswith("rmse"):
            ax.set_ylim(0, np.ceil(max(values+deviations)/10)*10)
        else:
            ax.set_ylim(np.floor(min(values-deviations)/10)*10, max(3, np.ceil(max(values+deviations)/10)*10+3))
            ax.axhline(0, color="black", lw=.5, ls=(0, (4, 3)))
        ax.set_xlim(-.40, 2.4)
        ax.set_xticks(np.arange(3), ["主验证", "2020", "2021"])
        ax.set_ylabel(ylabel, labelpad=3)
        # The largest pollution RMSE sits near the upper-left corner; keep b.
        # below that symbol rather than making the panel letter look attached.
        ax.text(.04, .90 if metric in ("bias_pollution", "rmse_pollution") else .97,
                chr(97+i)+".", transform=ax.transAxes, va="top")
        previous_report.open_axes(ax)
    axes[1, 1].set_axis_off()
    handles = [Line2D([], [], color="black", marker=m, markerfacecolor="white", markeredgewidth=.5,
                      markersize=3.2, linestyle="none", label=case[2]) for case, m in zip(cases, markers)]
    axes[1, 1].legend(handles=handles, loc="center", handlelength=1.8, labelspacing=.65, handletextpad=.55)
    save("figure1_selected_cases.csv", pd.concat([summary.loc[summary.augmentation.eq(a) & summary.policy.eq(p)].assign(figure_label=l) for a, p, l in cases]))
    return fig


def figure_bins(bins):
    cases = [("original_direction", "incumbent", "上轮·原方向GAN"),
             ("real_only", "guarded", "本轮·未增强"), ("bootstrap", "guarded", "本轮·配额重采样"),
             ("original_direction", "guarded", "本轮·原方向GAN")]
    selected = bins.loc[bins.fold.eq("main")]
    grouped = selected.groupby(["augmentation", "policy", "bin_index"], as_index=False).agg(
        n=("n", "first"), seed_count=("seed", "nunique"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
        bias_mean=("bias", "mean"), bias_sd=("bias", "std"))
    save("main_concentration_bin_summary.csv", grouped)
    parts = [grouped.loc[grouped.augmentation.eq(a) & grouped.policy.eq(p)].sort_values("bin_index") for a, p, _ in cases]
    counts = parts[0].n.to_numpy()
    assert all(np.array_equal(p.n, counts) and p.seed_count.eq(3).all() for p in parts)
    fig = plt.figure(figsize=(160*MM, 159*MM))
    axes = [fig.add_axes([.10, .55, .87, .435]), fig.add_axes([.10, .075, .87, .43])]
    markers = ("o", "s", "^", "D")
    styles = ("-", "--", ":", "-.")
    offsets = np.linspace(-.045, .045, 4)
    rmse_top = max((p.rmse_mean+p.rmse_sd).max() for p in parts)
    bias_low = min((p.bias_mean-p.bias_sd).min() for p in parts)
    bias_top = max((p.bias_mean+p.bias_sd).max() for p in parts)
    for i, metric in enumerate(("rmse", "bias")):
        ax = axes[i]
        for part, case, marker, style, offset in zip(parts, cases, markers, styles, offsets):
            ax.errorbar(np.arange(5)+offset, part[metric+"_mean"], yerr=part[metric+"_sd"],
                        color="black", marker=marker, linestyle=style, lw=.65, markersize=3.1,
                        markerfacecolor="white", markeredgewidth=.5, capsize=1.4, capthick=.5, elinewidth=.5)
        ax.set_xlim(-.42, 4.42)
        ax.set_xticks(np.arange(5), ["≤35", "(35,75]", "(75,115]", "(115,150]", ">150"])
        ax.set_xlabel("观测浓度区间/("+UNIT+")", labelpad=3)
        ax.set_ylabel(("RMSE" if metric == "rmse" else "平均偏差")+"/("+UNIT+")", labelpad=3)
        ax.text(.025, .975, chr(97+i)+".", transform=ax.transAxes, va="top")
        previous_report.open_axes(ax)
        if i == 0:
            ax.set_ylim(0, np.ceil(rmse_top/25)*25+10)
            for xpos, n in enumerate(counts):
                ax.text(xpos, .94, f"$n$={n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
            handles = [Line2D([], [], color="black", marker=m, linestyle=s, markerfacecolor="white",
                              markersize=3.1, markeredgewidth=.5, lw=.65, label=case[2]) for case, m, s in zip(cases, markers, styles)]
            ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(.035, .80), borderpad=0,
                      handlelength=2.4, handletextpad=.55, labelspacing=.5)
        else:
            ax.set_ylim(np.floor(bias_low/25)*25-5, max(15, np.ceil(bias_top/10)*10+5))
            ax.axhline(0, color="black", lw=.5, ls=(0, (4, 3)))
    return fig


def write_report(summary, frozen, complete, peak, metrics, qualification):
    rows = []
    for fold in FOLDS:
        for policy in ("guarded", "peak_tradeoff"):
            c = frozen["decisions"][fold][policy]
            spec = c["spec"]
            rows.append({"fold": fold, "policy": policy, "candidate": spec.get("candidate"),
                         "features": spec.get("features", "incumbent"), "target": spec.get("target", "incumbent"),
                         "leaf": spec.get("min_samples_leaf"), "weight": spec.get("scheme", "incumbent"),
                         "alpha": spec.get("alpha"), "fallback": c["fallback"], "inner_years": str(c["inner_years"])})
    choices = pd.DataFrame(rows)
    save("frozen_inner_choices.csv", choices)
    save("original_generator_qualification.csv", qualification)
    table_cols = ["fold", "augmentation", "policy", "rmse_all_mean", "rmse_pollution_mean", "rmse_gt115_mean", "rmse_gt150_mean",
                  "bias_pollution_mean", "bias_gt150_mean", "rmse_clean_mean", "pollution_precision_mean", "pollution_recall_mean"]
    ordered = summary.copy()
    ordered["_fold"] = ordered.fold.map({f: i for i, f in enumerate(FOLDS)})
    selected = ordered.loc[ordered.policy.isin(["incumbent", "guarded"])].sort_values(["_fold", "augmentation", "policy"])
    tradeoff = ordered.loc[ordered.policy.eq("peak_tradeoff")].sort_values(["_fold", "augmentation"])
    fixed = ordered.loc[ordered.policy.isin(ABLATIONS)].sort_values(["_fold", "augmentation", "policy"])
    original_comparison = []
    for fold in FOLDS:
        b = ordered.loc[ordered.fold.eq(fold) & ordered.augmentation.eq("original_direction") & ordered.policy.eq("incumbent")].iloc[0]
        a = ordered.loc[ordered.fold.eq(fold) & ordered.augmentation.eq("original_direction") & ordered.policy.eq("guarded")].iloc[0]
        original_comparison.append({"验证期": FOLD_LABELS[fold], "整体_前": b.rmse_all_mean, "整体_后": a.rmse_all_mean,
                                    "污染日_前": b.rmse_pollution_mean, "污染日_后": a.rmse_pollution_mean,
                                    "≤75误差变化%": 100*(a.rmse_clean_mean/b.rmse_clean_mean-1),
                                    "整体变化%": 100*(a.rmse_all_mean/b.rmse_all_mean-1)})
    core = pd.DataFrame(original_comparison)
    save("primary_original_GAN_pipeline_comparison.csv", core)
    main_peak = peak.loc[peak.augmentation.eq("original_direction") & peak.policy.eq("guarded")].sort_values("seed")
    main42 = main_peak.loc[main_peak.seed.eq(42)].iloc[0]
    short = [f"本轮真实内层拟合{complete['inner_fits']}次，外层新增拟合{complete['outer_new_fits']}次，保存189组结果。复用9套原方向GAN，第100轮样本及原门槛保持9/9通过，0个新GAN。主展示固定为训练内选定的guarded方案，没有按外层改选方案或种子。", "",
             core.round(2).to_markdown(index=False), "",
             f"主验证期普通日期误差增加约{core.iloc[0]['≤75误差变化%']:.1f}%，整体误差增加约{core.iloc[0]['整体变化%']:.1f}%；本轮保留为高值研究候选，不替换上轮主方案。其他折的改善不能抵消主折成本。", "",
             f"最高日仍明显低估：2023-01-10观测231.2，固定seed42从{main42.incumbent_prediction:.2f}降至{main42.predicted_pm25:.2f}。三个种子的本轮估计分别为"+"、".join(f"{x:.2f}" for x in main_peak.predicted_pm25)+"；没有挑选较好种子。", "",
             "额外12项为过程/季节统计输入，包括已知PM历史变化、前日DI/NO₂、驱动变化、前三日降水和年内周期；不是新增物化约束。选定配置还可能同时改变目标形式、叶节点、权重及混合系数。固定4个消融（history26/process38×level/delta，unit权重、leaf20、alpha1）单列，不能把选参组合收益全部归于物理特征。", "",
             "同方案配额重采样与GAN对照另列。历史输入用前日及更早实测值滚动更新，属于同日估计，非闭环多日预测；既有验证期已参与多轮探索，不是新的独立盲测。>150日期仍只有3/2/7天。"]
    (REPORT / "简短汇报.md").write_text("\n".join(short), encoding="utf-8")
    long_report = short + ["", "训练内冻参：", "", choices.to_markdown(index=False), "",
                          "Incumbent与guarded完整对照：", "", selected[table_cols].round(3).to_markdown(index=False), "",
                          "peak_tradeoff辅助方案及成本（不据外层优劣推广）：", "", tradeoff[table_cols].round(3).to_markdown(index=False), "",
                          "固定4个消融：", "", fixed[table_cols].round(3).to_markdown(index=False), "",
                          "所有误差线为三个保存种子之间的样本标准差，不是置信区间；未增强确定性拟合跨种子复用。配对百分比逐种子先算，再取均值/SD。精度与召回按估计PM₂.₅>75判定，必须连同≤75成本判断。原生成21变量的门槛保持，不代表新增过程输入或新回归估计获得完整化学机理验证。"]
    (REPORT / "完整结果.md").write_text("\n".join(long_report), encoding="utf-8")
    captions = ["图1 三折整体RMSE（a）、PM₂.₅>75日期RMSE（b）和平均偏差（c）。上轮为同原方向GAN的历史26训练内方案incumbent；本轮三种增强方案均使用各折真实训练内预先选定的guarded配置。符号与误差棒为3种子均值±样本标准差。不同输入、目标、权重及叶节点的选参组合不能解释为单项物理特征增益；同policy的未增强/重采样/GAN对照另存CSV。", "",
                "图2 主验证期固定浓度区间RMSE（a）与平均偏差（b）。n为实际日期数，偏差定义为估计减观测；误差棒为3个保存种子的样本标准差。>150仅3天；最高日231.2仍明显低估，不能据较好种子宣布极值问题解决。", "",
                "本轮仅复用9个原第100轮生成器样本，原方向门槛9/9通过；新增12项过程/季节统计输入不等同于新的物化约束。图中固定guarded流程，未根据外层选择最优policy。"]
    (REPORT / "图注.md").write_text("\n".join(captions), encoding="utf-8")


def main():
    loaded = load_complete()
    if loaded is None:
        print(json.dumps({"status": "awaiting_complete", "partial_results_published": False}))
        return
    metrics, bins, frozen, protocol, complete, qualification = loaded
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = aggregate(metrics)
    contrasts(metrics)
    peak = peak_cases(metrics)
    write_report(summary, frozen, complete, peak, metrics, qualification)
    previous_report.style()
    figures = [("Fig01_三折训练内方案对照", figure_comparison(summary)),
               ("Fig02_主验证期浓度段误差", figure_bins(bins))]
    sizes = []
    for name, fig in figures:
        fig.savefig(FIGURES / (name+".png"), dpi=600)
        fig.savefig(FIGURES / (name+".svg"))
        sizes.append({"name": name, "width_mm": fig.get_figwidth()/MM, "height_mm": fig.get_figheight()/MM})
        plt.close(fig)
    assert all(sha(p) == h for p, h in HASHES.items())
    audit = {"status": "passed", "sources_sha256": HASHES, "sources_unchanged": True,
             "outer_rows": 189, "bin_rows": 945, "three_seed_groups": 63,
             "primary_policy": "guarded frozen on chronological real-only inner validation",
             "peak_tradeoff_separately_reported_not_outer_selected": True,
             "four_fixed_ablations_preserved": list(ABLATIONS),
             "four_ablation_conditions": "unit weights, min_samples_leaf20, alpha1; history26/process38 × level/delta",
             "paired_changes_computed_per_seed": True, "no_outer_reselection": True, "no_seed_reselection": True,
             "new_GAN_fits": 0, "original_gate_qualification": "9/9 reused original generators",
             "no_report_training": True, "no_model_loading": True, "no_old_test_scoring": True,
             "fit_counts": {"inner": int(complete["inner_fits"]), "outer": int(complete["outer_new_fits"])},
             "figures": sizes, "raster_dpi": 600, "font_size_pt": 7, "axes_linewidth_pt": .5,
             "pdf_written": False}
    (REPORT / "report_integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "report": str(REPORT), "figures": 2, "inner_fits": complete["inner_fits"], "outer_fits": complete["outer_new_fits"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
