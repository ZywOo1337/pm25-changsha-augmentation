"""Read-only scale x grouping report on a shared raw-transition benchmark.

Own objective values have unlike scales and are not ranked across variants.
Reports wait for the completion marker, retain failed predictions as missing,
and never fit, load a model, select an outer winner, or modify prior results.
"""
from pathlib import Path
import hashlib
import json
import types

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_temporal_consistency_gan as prior

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/temporal_alignment_factorial_20261014"
FIRST = ROOT / "outputs/temporal_consistency_gan_20261014"
REPORT, FIGURES = OUT / "report", OUT / "report/figures"
FOLDS, SEEDS, PREDICTORS, WEIGHTS = prior.FOLDS, prior.SEEDS, prior.PREDICTORS, prior.WEIGHTS
VARIANTS = ("log_prev", "raw_prev", "log_transition", "raw_transition")
NEW = VARIANTS[1:]
GEN_ARMS = ("parent_epoch100", "continuation_control", *VARIANTS)
ARMS = (*GEN_ARMS, "training_selected", "bootstrap")
KEYS, GROUPS, METRICS = prior.KEYS, prior.GROUPS, prior.METRICS
COUNTS = tuple(c for c in prior.COUNTS if c != "n_generated")
LABELS = {"parent_epoch100": "原模型100轮", "continuation_control": "继续20轮λ=0",
          "log_prev": "对数DI·前日组", "raw_prev": "原DI·前日组",
          "log_transition": "对数DI·转变组", "raw_transition": "原DI·转变组",
          "training_selected": "训练内选定", "bootstrap": "配额重采样"}
MM, UNIT, HASHES = prior.MM, prior.UNIT, {}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")


def save(name, data): data.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def borrowed(function):
    """Reuse pure plotting/auditing code with private globals; prior stays intact."""
    context = dict(function.__globals__)
    context.update(globals())
    return types.FunctionType(function.__code__, context, function.__name__, function.__defaults__, function.__closure__)


def load_complete():
    if not (OUT / "experiment_complete.json").exists(): return None
    done = read_json(OUT / "experiment_complete.json")
    if not done.get("completed"): return None
    metrics, bins = read_csv(OUT / "validation_metrics.csv"), read_csv(OUT / "concentration_bin_metrics.csv")
    selection = read_json(OUT / "generator_selection_frozen.json")
    protocol = read_json(OUT / "protocol_before_training.json")["protocol"]
    training = read_json(OUT / "generator_training_complete.json")
    fits = read_csv(OUT / "predictor_fit_counts.csv")
    assert len(metrics) == done["prediction_rows"] == 288
    assert not metrics.duplicated(list(KEYS)).any()
    assert set(metrics.arm) == set(ARMS) and set(metrics.fold) == set(FOLDS) and set(metrics.seed) == set(SEEDS)
    assert set(metrics.predictor) == set(PREDICTORS) and set(metrics.synthetic_weight) == set(WEIGHTS)
    prior.boolean_column(metrics, "prediction_available")
    assert metrics.groupby(list(GROUPS)).seed.nunique().eq(3).all()
    good, bad = metrics.loc[metrics.prediction_available], metrics.loc[~metrics.prediction_available]
    assert len(good) == done["available_predictions"] and len(bins) == 5 * len(good)
    assert good[list(METRICS)].notna().all().all() and np.isfinite(good[list(METRICS)]).all().all()
    assert bad[list(METRICS)].isna().all().all()
    assert not bins.duplicated([*KEYS, "bin_index"]).any()
    pd.testing.assert_series_equal(bins.groupby(list(KEYS)).n.sum().sort_index(),
        good.set_index(list(KEYS)).n.sort_index(), check_names=False, check_dtype=False)
    assert done["new_GAN_fits"] == training["new_GAN_fits"] == 27
    assert done["prior_GAN_fits_reused"] == training["reused_generators"] == 27
    assert done["new_gate_fits"] == 0 and int(fits.new_regressor_fits.sum()) == done["new_regressor_fits"]
    assert selection["A_only"] and selection["B_never_selects"] and selection["no_downstream_selection"]
    assert selection["common_benchmark"] == "raw_transition" and len(selection["decisions"]) == 9
    assert protocol["fixed_temporal_coefficient"] == 1. and protocol["epochs_each"] == 20
    assert protocol["original_objectives_and_constraints_unchanged"] and protocol["no_outer_used_for_selection"]
    assert done["no_test_scoring"] and done["not_a_new_blind_test"] and not done["old_incumbents_replaced"]
    read_json(FIRST / "report/report_integrity_audit.json")
    read_csv(FIRST / "report/primary_matched_continuation_changes.csv")
    return metrics, bins, selection, protocol, done


def generator_tables(selection):
    rows, groups, initial, losses = [], [], [], []
    choices = {(r["fold"], int(r["seed"])): r for r in selection["decisions"]}
    for fold in FOLDS:
        for seed in SEEDS:
            base = OUT / f"fold_{fold}/seed_{seed}"
            audits = {arm: read_json(base / arm / "generative_audit.json") for arm in GEN_ARMS}
            decision = choices[(fold, seed)]
            chosen = decision["selected"]
            assert chosen in GEN_ARMS and sha(base / chosen / "generative_audit.json") == decision["audit_sha256"]
            audits["training_selected"] = audits[chosen]
            for arm, audit in audits.items():
                assert sha(audit["checkpoint"]) == audit["checkpoint_sha256"]
                assert audit["benchmark"] == "same raw_DI and real-training transition4 census for ALL arms"
                row = dict(fold=fold, seed=seed, arm=arm, source_profile=chosen if arm == "training_selected" else arm,
                    noise_sensitivity=audit["noise_sensitivity"],
                    noise_ratio_to_parent=audit["noise_sensitivity"] / audits["parent_epoch100"]["noise_sensitivity"],
                    **{"quality_" + k: v for k, v in audit["quality"].items()},
                    **{"noise_std_" + k: v for k, v in audit["noise_std_by_field"].items()})
                for bank in ("A", "B"):
                    common, own, original = audit["common_" + bank], audit["own_" + bank], audit["original_" + bank]
                    assert common["complete_eligible_census"] and common["covariance_scope"] == "weighted empirical population, ddof=0"
                    assert len(common["group_results"]) == 4
                    for field in ("loss", "mean", "delta_cov", "history_cov", "represented_groups"):
                        row[f"common_{bank}_{field}"] = common[field]
                        row[f"own_{bank}_{field}"] = None if own is None else own[field]
                    row[f"tail_DI_group_mean_abs_bias_{bank}"] = audit[f"tail_DI_group_mean_abs_bias_{bank}"]
                    for field in ("score", "qualified", "reconstruction", "moments"):
                        row[f"original_{bank}_{field}"] = original.get(field)
                    for group in common["group_results"]:
                        g = dict(fold=fold, seed=seed, arm=arm, bank=bank, group=group["group"],
                            name=group["name"], n=group["n_rows"], quota_mass=group["frozen_quota_mass"], represented=group["represented"])
                        for i, field in enumerate(("PM25", "DI", "NO2", "RI_proxy")):
                            g["mean_delta_residual_" + field] = group["mean_delta_residual_raw"][i]
                        groups.append(g)
                rows.append(row)
            old = read_json(FIRST / f"fold_{fold}/seed_{seed}/temporal_1/warm_start_inventory.json")
            for variant in NEW:
                folder = base / variant
                inventory, complete = read_json(folder / "warm_start_inventory.json"), read_json(folder / "training_complete.json")
                log = read_csv(folder / "training_losses.csv")
                assert inventory["variant"] == complete["variant"] == variant and inventory["temporal_weight"] == 1.
                assert complete["completed"] and complete["actual_gan_fits"] == 1 and complete["frozen_buffers_unchanged"]
                assert complete["new_adam_optimizers"] and not complete["exact_continuation"] and complete["no_extra_warmup"]
                assert inventory["reset_seed"] == old["reset_seed"] == seed + 26011
                for field in ("initial_cpu_rng_sha256", "initial_cuda_rng_sha256", "context_sha256", "real_sha256",
                              "endpoint_ids_sha256", "labels_sha256", "sampling_sha256", "config"):
                    assert inventory[field] == old[field], (fold, seed, variant, field)
                for field in ("generator", "critic", "mapping", "class_targets", "within_targets"):
                    assert inventory["initial_state_sha256"][field] == old["initial_state_sha256"][field]
                assert len(log) == 20 and log.epoch.tolist() == list(range(101, 121))
                assert np.isfinite(log.select_dtypes(include="number")).all().all()
                cfg = inventory["config"]
                formula = (log.adversarial + cfg["reconstruction_weight"] * log.reconstruction + cfg["moment_weight"] * log.moments +
                    cfg["peak_weight"] * log.peak + cfg["physics_weight"] * (log.diffusion + log.chemistry) +
                    cfg["class_consistency_weight"] * log.class_consistency + cfg["within_class_weight"] * log.within_class_moments + log.temporal_consistency)
                np.testing.assert_allclose(log.generator_total, formula, rtol=1e-5, atol=2e-5)
                losses.append(log.assign(fold=fold, seed=seed, arm=variant))
                initial.append(dict(fold=fold, seed=seed, arm=variant, reset_seed=inventory["reset_seed"],
                                    shared_initial_model_and_rng_match_first_log_prev=True, **inventory["initial_state_sha256"]))
    data = pd.DataFrame(rows)
    assert len(data) == 63
    assert data.loc[data.arm.isin(["parent_epoch100", "training_selected"]), "quality_passed"].eq(True).all()
    save("generator_per_seed.csv", data)
    save("common_A_B_condition_group_residuals.csv", pd.DataFrame(groups))
    save("new_training_losses.csv", pd.concat(losses, ignore_index=True))
    save("new_initial_hashes_vs_first_round.csv", pd.DataFrame(initial))
    save("frozen_training_choices.csv", pd.DataFrame(selection["decisions"]))
    specs = {"seed_count": ("seed", "nunique"), "original_gate_pass_count": ("quality_passed", "sum"),
             "original_A_qualified_count": ("original_A_qualified", "sum"), "original_B_qualified_count": ("original_B_qualified", "sum")}
    for field in data.select_dtypes(include="number"):
        if field != "seed": specs[field + "_mean"], specs[field + "_sd"] = (field, "mean"), (field, "std")
    summary = data.groupby(["fold", "arm"], as_index=False, sort=False).agg(**specs)
    save("generator_three_seed_mean_sd.csv", summary)
    return data, summary


def predictive_tables(metrics, bins):
    specs = {"planned_seed_count": ("seed", "nunique"), "available_seed_count": ("prediction_available", "sum")}
    for count in COUNTS: specs[count] = (count, "first")
    for field in METRICS: specs[field + "_mean"], specs[field + "_sd"] = (field, "mean"), (field, "std")
    summary = metrics.groupby(list(GROUPS), as_index=False, sort=False).agg(**specs)
    assert len(summary) == 96 and summary.planned_seed_count.eq(3).all()
    summary["complete_three_seed"] = summary.available_seed_count.eq(3)
    save("validation_per_seed.csv", metrics); save("validation_three_seed_mean_sd.csv", summary)
    save("validation_missing_prediction_rows.csv", metrics.loc[~metrics.prediction_available])
    counts = bins.groupby(["fold", "bin_index"])["n"].agg(["first", "nunique"])
    assert counts["nunique"].eq(1).all()
    grid = pd.MultiIndex.from_product([FOLDS, ARMS, PREDICTORS, WEIGHTS, range(5)], names=[*GROUPS, "bin_index"]).to_frame(index=False)
    grouped = bins.groupby([*GROUPS, "bin_index"], as_index=False).agg(available_seed_count=("seed", "nunique"),
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), bias_mean=("bias", "mean"), bias_sd=("bias", "std"))
    grouped = grid.merge(grouped, how="left", on=[*GROUPS, "bin_index"], validate="one_to_one")
    grouped["available_seed_count"] = grouped.available_seed_count.fillna(0).astype(int)
    grouped = grouped.merge(counts["first"].rename("n").reset_index(), on=["fold", "bin_index"], validate="many_to_one")
    grouped["complete_three_seed"] = grouped.available_seed_count.eq(3)
    save("concentration_bin_three_seed_mean_sd.csv", grouped)
    return summary, grouped


def paired(data, fields, keys, comparisons, availability=None):
    rows = []
    for before, after, name in comparisons:
        m = data.loc[data.arm.eq(after)].drop(columns="arm").merge(data.loc[data.arm.eq(before)].drop(columns="arm"),
            on=keys, suffixes=("_after", "_before"), validate="one_to_one")
        for r in m.to_dict("records"):
            valid = True if availability is None else bool(r[availability + "_after"] and r[availability + "_before"])
            d = {"contrast": name, "before_arm": before, "after_arm": after, **{k: r[k] for k in keys}, "paired_available": valid}
            for field in fields:
                a, b = r[field + "_after"], r[field + "_before"]
                d[field + "_before"], d[field + "_after"] = b, a
                d[field + "_difference"] = a - b if valid else np.nan
                if not field.startswith("bias"):
                    d[field + "_change_pct"] = 100 * (a / b - 1) if valid and pd.notna(b) and b != 0 else np.nan
            rows.append(d)
    per_seed = pd.DataFrame(rows)
    specs = {"planned_seed_count": ("seed", "nunique"), "available_pair_count": ("paired_available", "sum")}
    for c in per_seed:
        if c.endswith(("_difference", "_change_pct")): specs[c + "_mean"], specs[c + "_sd"] = (c, "mean"), (c, "std")
    summary = per_seed.groupby(["contrast", *[k for k in keys if k != "seed"]], as_index=False, sort=False).agg(**specs)
    return per_seed, summary


def factorial(data, fields, keys, availability=None):
    frames = {a: data.loc[data.arm.eq(a)].set_index(keys) for a in VARIANTS}
    assert all(frames[a].index.equals(frames[VARIANTS[0]].index) for a in VARIANTS)
    rows = []
    for key in frames[VARIANTS[0]].index:
        vals = {a: frames[a].loc[key] for a in VARIANTS}
        valid = availability is None or all(bool(vals[a][availability]) for a in VARIANTS)
        for effect in ("scale_average", "group_average", "scale_by_group_interaction"):
            row = dict(zip(keys, key)); row.update(effect=effect, complete_four_arms=valid)
            for field in fields:
                ll, rl, lr, rr = [vals[a][field] for a in VARIANTS]
                result = .5 * (rl + rr - ll - lr) if effect == "scale_average" else \
                         .5 * (lr + rr - ll - rl) if effect == "group_average" else rr - rl - lr + ll
                row[field + "_difference"] = result if valid else np.nan
            rows.append(row)
    per_seed = pd.DataFrame(rows)
    specs = {"planned_seed_count": ("seed", "nunique"), "complete_four_arm_seed_count": ("complete_four_arms", "sum")}
    for field in fields: specs[field + "_difference_mean"], specs[field + "_difference_sd"] = (field + "_difference", "mean"), (field + "_difference", "std")
    summary = per_seed.groupby(["effect", *[k for k in keys if k != "seed"]], as_index=False, sort=False).agg(**specs)
    return per_seed, summary


def all_contrasts(metrics, generators):
    comparisons = [("continuation_control", "raw_transition", "raw_transition_vs_matched_control_primary"),
        ("parent_epoch100", "continuation_control", "continuation_vs_parent"),
        ("parent_epoch100", "training_selected", "training_A_workflow_vs_parent"),
        ("log_prev", "raw_prev", "DI_scale_in_previous_groups"), ("log_transition", "raw_transition", "DI_scale_in_transition_groups"),
        ("log_prev", "log_transition", "grouping_with_log_DI"), ("raw_prev", "raw_transition", "grouping_with_raw_DI"),
        ("bootstrap", "raw_transition", "raw_transition_vs_matched_bootstrap"), ("bootstrap", "training_selected", "training_A_workflow_vs_matched_bootstrap")]
    p, ps = paired(metrics, METRICS, ["fold", "seed", "predictor", "synthetic_weight"], comparisons, "prediction_available")
    save("predictive_matched_contrasts_per_seed.csv", p); save("predictive_matched_contrasts_mean_sd.csv", ps)
    gf = ["common_A_loss", "common_B_loss", "tail_DI_group_mean_abs_bias_A", "tail_DI_group_mean_abs_bias_B", "noise_sensitivity", "original_A_score", "original_B_score"]
    g, gs = paired(generators, gf, ["fold", "seed"], comparisons[:-2], "quality_passed")
    save("common_generative_matched_contrasts_per_seed.csv", g); save("common_generative_matched_contrasts_mean_sd.csv", gs)
    for prefix, data, fields, keys, available in [("predictive", metrics, METRICS, ["fold", "seed", "predictor", "synthetic_weight"], "prediction_available"),
                                                ("common_generative", generators, gf, ["fold", "seed"], "quality_passed")]:
        f, fs = factorial(data, fields, keys, available)
        save(prefix + "_factorial_effects_per_seed.csv", f); save(prefix + "_factorial_effects_mean_sd.csv", fs)
    # Same arm/predictor weight contrast is kept separate from the GAN factors.
    copies = metrics.copy(); copies["weight_arm"] = copies.synthetic_weight.map({.25: "w0p25", 1.: "w1"})
    copies = copies.rename(columns={"arm": "generator_arm", "weight_arm": "arm"}).drop(columns="synthetic_weight")
    w, ws = paired(copies, METRICS, ["fold", "seed", "generator_arm", "predictor"], [("w0p25", "w1", "synthetic_weight1_vs_0p25")], "prediction_available")
    save("synthetic_weight_contrasts_per_seed.csv", w); save("synthetic_weight_contrasts_mean_sd.csv", ws)
    return ps, gs


def three_panel(table, cases, fields, labels, count_column=None):
    fig, axes = plt.subplots(2, 2, figsize=(160 * MM, 140 * MM))
    fig.subplots_adjust(left=.14, right=.97, bottom=.105, top=.975, wspace=.36, hspace=.30)
    markers, offsets = ("o", "s", "^", "D", "v", ">"), np.linspace(-.21, .21, len(cases))
    for i, (ax, field, ylabel) in enumerate(zip((axes[0, 0], axes[0, 1], axes[1, 0]), fields, labels)):
        bounds = []
        for arm, marker, offset in zip(cases, markers, offsets):
            part = table.loc[table.arm.eq(arm)].set_index("fold").loc[list(FOLDS)]
            y, sd = part[field + "_mean"].to_numpy(float), part[field + "_sd"].to_numpy(float)
            use = np.isfinite(y) & np.isfinite(sd)
            if count_column: use &= part[count_column].eq(3).to_numpy()
            if use.any():
                ax.errorbar(np.arange(3)[use]+offset, y[use], yerr=sd[use], fmt=marker, color="black", markersize=3.,
                    markerfacecolor="white", markeredgewidth=.5, capsize=1.3, capthick=.5, elinewidth=.5)
                bounds.extend(np.r_[y[use]-sd[use], y[use]+sd[use]])
            if count_column:
                for pos in np.flatnonzero(~use): ax.text(pos+offset, .04+.07*cases.index(arm),
                    f"NA\n{int(part.iloc[pos][count_column])}/3", transform=ax.get_xaxis_transform(), ha="center", fontsize=6.)
        maximum = max(bounds)
        ax.set_ylim(0, np.ceil(maximum/10)*10+3 if field.startswith("rmse") else maximum*1.16)
        if field == "noise_ratio_to_parent": ax.axhline(1, ls=(0, (4, 3)), color="black", lw=.5)
        ax.set_xlim(-.44, 2.44); ax.set_xticks(range(3), ["主验证", "2020", "2021"])
        ax.set_ylabel(ylabel, labelpad=3); ax.text(.035, .96, chr(97+i)+".", transform=ax.transAxes, va="top")
        prior.style_reference.open_axes(ax)
    axes[1, 1].set_axis_off()
    axes[1, 1].legend(handles=[Line2D([], [], color="black", marker=m, linestyle="none", markerfacecolor="white",
        markeredgewidth=.5, markersize=3., label=LABELS[a]) for a, m in zip(cases, markers)], loc="center", labelspacing=.6)
    return fig


def figure_bins(bins):
    # The first-round figure implementation is pure; replace its single fixed
    # arm constant recursively in the private code object, keeping all geometry.
    def changed(code):
        constants = tuple(changed(c) if isinstance(c, types.CodeType) else
            tuple("raw_transition" if x == "temporal_1" else x for x in c) if isinstance(c, tuple) else
            "raw_transition" if c == "temporal_1" else c for c in code.co_consts)
        return code.replace(co_consts=constants)
    function = borrowed(prior.figure_bins)
    function = types.FunctionType(changed(function.__code__), function.__globals__, function.__name__, function.__defaults__)
    return function(bins)


def write_report(summary, gens, gpairs, ppairs, selection, done, peak):
    primary = summary.loc[summary.predictor.eq("history26_guarded") & summary.synthetic_weight.eq(.25)]
    save("primary_history26_weight0p25.csv", primary)
    costs = ppairs.loc[ppairs.contrast.eq("raw_transition_vs_matched_control_primary") & ppairs.predictor.eq("history26_guarded") & ppairs.synthetic_weight.eq(.25),
        ["fold", "available_pair_count", "rmse_all_change_pct_mean", "rmse_pollution_change_pct_mean", "rmse_gt150_change_pct_mean", "rmse_clean_change_pct_mean", "bias_pollution_difference_mean"]]
    save("primary_matched_control_changes.csv", costs)
    generated = gpairs.loc[gpairs.contrast.eq("raw_transition_vs_matched_control_primary"),
        ["fold", "common_B_loss_change_pct_mean", "tail_DI_group_mean_abs_bias_B_change_pct_mean", "noise_sensitivity_change_pct_mean"]]
    save("primary_common_B_DI_noise_changes.csv", generated)
    gates = gens[["fold", "arm", "original_gate_pass_count", "original_A_qualified_count", "original_B_qualified_count"]]
    save("original_qualification_counts.csv", gates)
    cdisplay = costs.rename(columns={"fold": "验证期", "available_pair_count": "有效配对数", "rmse_all_change_pct_mean": "整体变化/%",
        "rmse_pollution_change_pct_mean": ">75误差变化/%", "rmse_gt150_change_pct_mean": ">150误差变化/%", "rmse_clean_change_pct_mean": "≤75误差变化/%", "bias_pollution_difference_mean": ">75偏差变化"})
    gdisplay = generated.rename(columns={"fold": "验证期", "common_B_loss_change_pct_mean": "共同B矩变化/%",
        "tail_DI_group_mean_abs_bias_B_change_pct_mean": "高值DI组均值绝对偏差变化/%", "noise_sensitivity_change_pct_mean": "噪声响应变化/%"})
    for frame in (cdisplay, gdisplay): frame["验证期"] = frame["验证期"].map(prior.FOLD_LABELS)
    main = costs.loc[costs.fold.eq("main")].iloc[0]
    conclusion = "本轮不按外层误差挑赢家，保留旧主方案。"
    if main.available_pair_count != 3: conclusion += f"主对照仅有{int(main.available_pair_count)}/3完整配对，不能作三种子收益判断。"
    elif main.rmse_pollution_change_pct_mean >= 0: conclusion += "主验证期>75日期RMSE未下降；生成端的DI或时间矩改善不能代替预测改善。"
    else: conclusion += "主验证期>75日期RMSE下降，仍须同时看普通日成本和极值低估；该结果来自既有探索性验证。"
    cases = peak.loc[peak.seed.eq(42) & peak.predictor.eq("history26_guarded") & peak.synthetic_weight.eq(.25) &
        peak.arm.isin(["parent_epoch100", "continuation_control", "log_prev", "raw_transition", "training_selected"])].copy()
    cases["arm"] = cases.arm.map(LABELS)
    choices = pd.Series([r["selected"] for r in selection["decisions"]]).value_counts().to_dict()
    failed = gates.loc[gates.original_gate_pass_count.lt(3), ["fold", "arm", "original_gate_pass_count"]]
    failure_note = "全部原资格通过。" if failed.empty else (
        "原资格失败分支保留缺测：" + "; ".join(f"{r.fold}/{r.arm}通过{int(r.original_gate_pass_count)}/3"
        for r in failed.itertuples()) + "。四格交互只用四臂均合格的相同seed，不填0。")
    short = [f"第二轮为DI原尺度/对数×前日三组/转变四组的2×2实验，均固定λ=1、额外20轮、原损失与资格。新训27个GAN，复用原模型、λ0和首轮log_prev各9个（共27个）；新增回归拟合{done['new_regressor_fits']}次，0新门控。旧基线生成器与预测模型复制复用，没有重新fit。", "",
        "主对照固定raw_transition对同20轮λ0，使用history26原训练内方案、合成权重.25。变化率逐seed先算，再汇总：", "", cdisplay.round(2).to_markdown(index=False), "", conclusion, "",
        "所有生成器统一用原尺度DI/转变四组的common B比较，各自训练目标loss跨尺度不可直接比：", "", gdisplay.round(2).to_markdown(index=False), "",
        "高值DI指标是配额加权条件组均值绝对偏差，单位m²·s⁻¹，不是逐日MAE。common A/B是AP拒绝前的全eligible训练生成探针，不能把该DI改善直接称为最终接受集偏移修复。转变组由真实训练前日/终点PM是否>75划定，仅用于GAN训练和审计，不作验证或推理真值路由。", "",
        failure_note, "",
        f"A冻结选择：{json.dumps(choices, ensure_ascii=False)}；B不重选。最高日2023-01-10观测231.2，固定seed42：", "",
        cases[["arm", "prediction_available", "predicted_pm25", "bias"]].rename(columns={"arm": "方案", "prediction_available": "有预测", "predicted_pm25": "估计浓度", "bias": "偏差"}).round(2).to_markdown(index=False), "",
        "首轮对数/前日方案的时间矩改善未带来>75预测收益，原报告原样保留。四格成对尺度/分组效果及交互、process38固定unit/leaf20、权重1和配额重采样对照另存CSV。前日实测历史滚动更新属于当日估计，既有验证不是新盲测；>150仅3/2/7天。"]
    (REPORT / "简短汇报.md").write_text("\n".join(short), encoding="utf-8")
    long = short + ["", "主历史26/.25完整结果：", "", primary[["fold", "arm", "available_seed_count", "rmse_all_mean", "rmse_pollution_mean", "rmse_gt115_mean", "rmse_gt150_mean", "rmse_clean_mean", "bias_pollution_mean", "bias_gt150_mean", "pollution_precision_mean", "pollution_recall_mean"]].round(3).to_markdown(index=False), "",
        "原资格通过数（每组/3）：", "", gates.to_markdown(index=False), "",
        "交互差为raw_transition−raw_prev−log_transition+log_prev；尺度主效应为两种分组下raw−log的平均，分组主效应为两种尺度下transition−prev的平均，先对相同seed计算再汇总均值/样本SD。它们是固定配置实验内的差值，不是大气因果估计或外层选优依据。", "",
        "单分支生成诊断保留所有3个种子的原始审计及资格数量；生成端配对效应和四格交互只使用原资格均通过的配对seed，失败raw_prev的审计仍可查看，不进入合格四格均值。", "",
        "common A/B使用相同训练eligible census、相同配额、相同私有噪声及原尺度标准化；own_A/B仅存作各目标诊断，不能横跨log/raw或3/4组给出改善率。噪声响应仍是固定context重复噪声的输出SD指标，并非分布多样性的充分证明。误差棒为种子间样本标准差，不是CI；有缺失种子的图示组记NA，不将失败分支赋0分。", "",
        "A/B历史参与GAN训练，B独立的是噪声而非未见时间数据。新生成器均旧第100轮权重warm-start、新Adam，非精确续训；原物化系数、范围、AP类别、硬恒等式、PM峰值上限及方向资格不放宽。统计约束和RI代理不等同于完整化学动力学。"]
    (REPORT / "完整结果.md").write_text("\n".join(long), encoding="utf-8")
    (REPORT / "图注.md").write_text("\n\n".join([
        "图1 各生成方案统一原尺度DI/真实训练转变四组的common B矩偏差（a）、高值条件组DI均值绝对偏差（b）与固定context噪声响应/原模型比值（c）。common B为AP拒绝前的训练全eligible探针，并非最终接受集。高值组指真实训练终点PM>75的低→高及高→高两组；b是组均值偏差绝对值的配额加权均值，不是逐日MAE。原尺度/对数与前日三组/转变四组构成固定2×2；符号为3种子均值±样本SD，c逐种子取比。原资格通过数另存CSV。",
        "图2 主history26/原guarded/.25回归方案三折整体RMSE（a）、>75日期RMSE（b）及≤75日期RMSE（c）。原尺度/转变组对同20轮λ0为主对照，训练内选定仅依据A冻结、B不重选；原资格失败为缺测，不补零。误差棒为3种子样本SD。",
        "图3 主验证期同主回归方案固定浓度区间RMSE（a）与偏差（b）。偏差为估计减观测；n为日期数量。误差棒为3种子样本SD，空区间或缺少种子的方案留空；>150仅3天，不据单个较好种子认定峰值问题解决。",
        "GAN约束及共同矩审计的转变组标签仅来自训练前缀，未用于预测路由；图3观测浓度区间用于验证误差诊断。基线与首轮模型直接复用，旧负结果未修改；本轮仍为既有验证探索，没有新测试或替换旧方案。"]), encoding="utf-8")


def main():
    loaded = load_complete()
    if loaded is None:
        print(json.dumps({"status": "awaiting_complete", "partial_results_published": False})); return
    metrics, bins, selection, protocol, done = loaded
    FIGURES.mkdir(parents=True, exist_ok=True)
    generators, gens = generator_tables(selection)
    lookup = generators.set_index(["fold", "seed", "arm"])["quality_passed"]
    choices = {(r["fold"], r["seed"]): r["selected"] for r in selection["decisions"]}
    for row in metrics.itertuples():
        if row.arm != "bootstrap": assert bool(row.prediction_available) == bool(lookup.loc[(row.fold, row.seed, row.arm)])
        assert row.source_profile == (choices[(row.fold, row.seed)] if row.arm == "training_selected" else row.arm)
    summary, bin_summary = predictive_tables(metrics, bins)
    peak, observation_hashes = borrowed(prior.prediction_audit_and_cases)(metrics, selection)
    # The copied baselines are byte-for-byte numerical controls, not new fits.
    for arm, source in {"parent_epoch100": "parent_epoch100", "continuation_control": "continuation_control", "log_prev": "temporal_1", "bootstrap": "bootstrap"}.items():
        for r in metrics.loc[metrics.arm.eq(arm) & metrics.prediction_available].itertuples():
            old = read_csv(FIRST / f"fold_{r.fold}/seed_{r.seed}/predictors/{source}/weight_{r.synthetic_weight:g}/{r.predictor}/predictions.csv")
            current = read_csv(OUT / f"fold_{r.fold}/seed_{r.seed}/predictors/{arm}/weight_{r.synthetic_weight:g}/{r.predictor}/predictions.csv")
            pd.testing.assert_frame_equal(old, current, check_exact=True)
    ppairs, gpairs = all_contrasts(metrics, generators)
    write_report(summary, gens, gpairs, ppairs, selection, done, peak)
    prior.style_reference.style()
    primary = summary.loc[summary.predictor.eq("history26_guarded") & summary.synthetic_weight.eq(.25)]
    cases = ("parent_epoch100", "continuation_control", "raw_transition", "training_selected", "bootstrap")
    save("figure1_common_generation.csv", gens.loc[gens.arm.isin(GEN_ARMS)])
    save("figure2_primary_predictive_cases.csv", primary.loc[primary.arm.isin(cases)])
    figures = [("Fig01_共同矩DI偏差及噪声", three_panel(gens, GEN_ARMS,
        ("common_B_loss", "tail_DI_group_mean_abs_bias_B", "noise_ratio_to_parent"),
        ("共同B矩偏差", "高值组DI均值绝对偏差/(m²·s⁻¹)", "噪声响应/原模型"))),
        ("Fig02_三折固定回归对照", three_panel(primary, cases, ("rmse_all", "rmse_pollution", "rmse_clean"),
        ("整体RMSE/("+UNIT+")", "PM₂.₅>75 RMSE/("+UNIT+")", "PM₂.₅≤75 RMSE/("+UNIT+")"), "available_seed_count")),
        ("Fig03_主验证期浓度段误差", figure_bins(bin_summary))]
    dimensions = []
    for name, fig in figures:
        fig.savefig(FIGURES / (name+".png"), dpi=600); fig.savefig(FIGURES / (name+".svg"))
        dimensions.append(dict(name=name, width_mm=fig.get_figwidth()/MM, height_mm=fig.get_figheight()/MM)); plt.close(fig)
    HASHES[str(Path(__file__).resolve())] = sha(__file__)
    assert all(sha(p) == h for p, h in HASHES.items())
    audit = dict(status="passed", sources_sha256=HASHES, sources_unchanged=True, validation_rows=288,
        available_predictions=int(metrics.prediction_available.sum()), bin_rows=len(bins), planned_three_seed_groups=96,
        complete_three_seed_groups=int(summary.complete_three_seed.sum()), common_benchmark="raw_transition census A/B for all arms",
        own_objectives_not_compared_across_scales=True, DI_metric="absolute bias of conditional group means, not daily MAE",
        primary_contrast="raw_transition vs matched20epoch continuation", primary_predictor="history26_guarded", primary_weight=.25,
        factorial_variants=list(VARIANTS), factorial_effects_computed_per_seed=True,
        factorial_effects_require_four_qualified_arms=True, paired_percentages_computed_per_seed=True,
        no_outer_reselection=True, no_seed_selection=True, B_never_selects=True, missing_scores_not_imputed=True,
        new_GAN_fits=27, previous_generators_reused=27, new_regressor_fits=done["new_regressor_fits"], new_gate_fits=0,
        new_initial_models_and_rng_exactly_match_first_log_prev=True, saved_predictions_recomputed=True,
        copied_baseline_predictions_exactly_match_first_round=True, observation_hashes=observation_hashes,
        first_negative_report_preserved=True, no_report_fitting=True, no_model_loading=True, no_old_test_scoring=True,
        original_constraints_not_weakened=True, old_incumbents_replaced=False, figures=dimensions, raster_dpi=600, font_size_pt=7, pdf_written=False)
    (REPORT / "report_integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "report": str(REPORT), "figures": 3, "available_predictions": audit["available_predictions"], "new_regressor_fits": done["new_regressor_fits"]}, ensure_ascii=False))


if __name__ == "__main__": main()
