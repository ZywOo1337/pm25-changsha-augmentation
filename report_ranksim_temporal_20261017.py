"""Zero-fit, all-seed report of the prespecified MSE + RankSim experiment.

Reads only saved result CSV/JSON.  It does not open checkpoints, fit a model,
read source measurements, choose an epoch, or select a favourable policy/seed.
"""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from report_epl_mlp_20261017 import cjk, style, axes_style, save_figure

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT/"outputs/ranksim_temporal_20261017"
BASELINE = ROOT/"outputs/positive_temporal_20261017"
BACKGROUND = ROOT/"outputs/affine_composition_20261016/report/all45_groups_mean_sd.csv"
PROBE = ROOT/"diagnostics/ranksim_representation_20261017"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
METHODS = ("MSE", "MSE_RankSim")
POLICIES = ("selected", "fixed200")
FLABEL = {"main": "主期", "historical_2020": "2020期", "historical_2021": "2021期"}
MLABEL = {"MSE": "MSE", "MSE_RankSim": "MSE＋RankSim"}
PLABEL = {"selected": "训练内选轮次", "fixed200": "固定200轮"}
COLOR = {"MSE": "#0072B2", "MSE_RankSim": "#D55E00"}
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() in (".xlsx", ".pt", ".joblib", ".npz") or path.name == "supplied_data.csv":
        raise ValueError("This zero-fit report accepts saved result CSV/JSON only.")
    digest = sha(path)
    if str(path) in HASHES and HASHES[str(path)] != digest:
        raise RuntimeError(f"Report input changed: {path}")
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def js(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save(folder, name, frame):
    frame.to_csv(folder/name, index=False, encoding="utf-8-sig")


def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{float(value):.{digits}f}"


def recompute_metrics(metrics, out):
    frames, receipts, rows = {}, [], []
    required = {"n", "rmse_all", "rmse_high", "rmse_clean", "false_alarm_count", "missed_high_count",
                "n_transition_down", "rmse_transition_down", "mae_transition_down", "bias_transition_down"}
    if not required.issubset(metrics.columns):
        raise ValueError(f"Missing saved metrics: {sorted(required-set(metrics.columns))}")
    for record in metrics.to_dict("records"):
        fold, seed, method, policy = record["fold"], int(record["seed"]), record["method"], record["policy"]
        path = Path(record["prediction_path"]).resolve()
        if not path.is_relative_to(ROOT/"outputs"):
            raise ValueError("Prediction paths must stay within saved project outputs.")
        origin = BASELINE if method == "MSE" else out
        expected_path = (origin/f"fold_{fold}"/"outer"/f"seed_{seed}"/method/policy/"predictions.csv").resolve()
        if path != expected_path:
            raise ValueError(f"Saved baseline/new prediction origin differs from the frozen schema: {path}")
        frame = csv(path)
        frame["date"] = pd.to_datetime(frame.date)
        if (not frame.date.is_monotonic_increasing or frame.date.duplicated().any() or
                frame.date.max() > pd.Timestamp("2023-08-31")):
            raise ValueError("Only the prespecified, already-seen validation dates may enter this report.")
        y, p, lag = (frame[name].to_numpy(float) for name in
                     ("observed_pm25", "predicted_pm25", "observed_lag1"))
        if not np.isfinite(np.column_stack((y, p, lag))).all():
            raise ValueError("Do not omit nonfinite predictions.")
        if (p < 0).any():
            raise ValueError("A common nonnegative output model emitted a negative concentration.")
        e, high, delta = p-y, y > 75, y-lag
        values = dict(n=len(y), rmse_all=float(np.sqrt(np.mean(e**2))), mae=float(abs(e).mean()),
                      r2=float(1-np.sum(e**2)/np.sum((y-y.mean())**2)),
                      false_alarm_count=int(((p > 75)&~high).sum()),
                      missed_high_count=int(((p <= 75)&high).sum()),
                      n_negative_prediction=int((p < 0).sum()))
        for name, mask in (("high", high), ("clean", ~high), ("gt115", y > 115), ("gt150", y > 150),
                           ("high_rise", high&(delta > 0)), ("high_fall", high&(delta < 0)),
                           ("transition_down", (lag > 75)&~high)):
            error = e[mask]
            values["n_"+name] = int(mask.sum())
            values["rmse_"+name] = float(np.sqrt(np.mean(error**2))) if len(error) else np.nan
            values["mae_"+name] = float(abs(error).mean()) if len(error) else np.nan
            values["bias_"+name] = float(error.mean()) if len(error) else np.nan
        peak, maximum = int(y.argmax()), int(p.argmax())
        values.update(below_fraction_high=float((e[high] < 0).mean()), peak_observed=float(y[peak]),
                      peak_prediction=float(p[peak]), maximum_prediction=float(p[maximum]),
                      global_peak_date_offset_days=int((frame.date.iloc[maximum]-frame.date.iloc[peak]).days))
        differences = []
        for key, expected in values.items():
            if key not in record:
                continue
            actual = float(record[key])
            if pd.isna(expected):
                if not pd.isna(actual):
                    raise ValueError("Saved nonempty metric for empty group.")
            else:
                if not np.isfinite(actual):
                    raise ValueError("Nonfinite saved metric for nonempty group.")
                differences.append(abs(expected-actual))
        maximum_error = float(max(differences, default=0))
        if maximum_error > 1e-8:
            raise ValueError(f"Prediction/metric disagreement: {fold}/{seed}/{method}/{policy}: {maximum_error}")
        for key, expected in (("peak_date", frame.date.iloc[peak]),
                              ("maximum_prediction_date", frame.date.iloc[maximum])):
            if key in record and pd.Timestamp(record[key]) != expected:
                raise ValueError(f"Saved peak-date disagreement: {key}")
            record[key] = expected.strftime("%Y-%m-%d")
        record.update(values)
        rows.append(record)
        frames[fold, seed, method, policy] = frame
        receipts.append(dict(fold=fold, seed=seed, method=method, policy=policy, n=len(y),
                             maximum_metric_error=maximum_error, n_transition_down=values["n_transition_down"],
                             minimum_prediction=float(p.min()), maximum_prediction=float(p.max())))
    for fold in FOLDS:
        available = [frame for (name, _, _, _), frame in frames.items() if name == fold]
        for frame in available[1:]:
            pd.testing.assert_series_equal(frame.date, available[0].date, check_names=False)
            np.testing.assert_array_equal(frame.observed_pm25, available[0].observed_pm25)
            np.testing.assert_array_equal(frame.observed_lag1, available[0].observed_lag1)
    return pd.DataFrame(rows), frames, pd.DataFrame(receipts)


def summaries_and_pairs(metrics):
    exclude = {"seed", "epochs", "selected_epoch", "actual_new_fits", "reused_baseline", "reused_old_reference"}
    numeric = [key for key in metrics if key not in exclude and pd.api.types.is_numeric_dtype(metrics[key])]
    groups = []
    for fold in FOLDS:
        for policy in POLICIES:
            for method in METHODS:
                sub = metrics.loc[metrics.fold.eq(fold)&metrics.policy.eq(policy)&metrics.method.eq(method)]
                row = dict(fold=fold, policy=policy, method=method, n_available=len(sub), n_expected=3)
                for key in numeric:
                    row[key+"_mean"] = float(sub[key].mean())
                    row[key+"_sd"] = float(sub[key].std(ddof=1))
                groups.append(row)
    indexed = metrics.set_index(["fold", "seed", "method", "policy"])
    pairs = []
    for fold in FOLDS:
        for policy in POLICIES:
            for seed in SEEDS:
                a, b = indexed.loc[fold, seed, "MSE_RankSim", policy], indexed.loc[fold, seed, "MSE", policy]
                row = dict(fold=fold, seed=seed, policy=policy, contrast="MSE_RankSim-MSE", complete_pair=True)
                for key in numeric:
                    row["RankSim_"+key], row["MSE_"+key] = float(a[key]), float(b[key])
                    row["difference_"+key] = float(a[key]-b[key])
                    if key.startswith("rmse_") or key.startswith("mae"):
                        row["percent_"+key] = 100.*float(a[key]-b[key])/float(b[key]) if b[key] != 0 else np.nan
                row["strict_guard_passed"] = bool(row["difference_rmse_high"] < -1e-10 and
                    row["difference_rmse_all"] <= 1e-10 and row["difference_rmse_clean"] <= 1e-10)
                pairs.append(row)
    pairs = pd.DataFrame(pairs)
    aggregate = []
    difference_columns = [key for key in pairs if key.startswith(("difference_", "percent_"))]
    for (fold, policy), sub in pairs.groupby(["fold", "policy"], sort=False):
        row = dict(fold=fold, policy=policy, n_complete_pairs=len(sub),
                   strict_guard_passed=int(sub.strict_guard_passed.sum()),
                   ordinary_RMSE_increased_count=int(sub.difference_rmse_clean.gt(1e-10).sum()),
                   transition_RMSE_decreased_count=int(sub.difference_rmse_transition_down.lt(-1e-10).sum()))
        for key in difference_columns:
            row[key+"_mean"], row[key+"_sd"] = float(sub[key].mean()), float(sub[key].std(ddof=1))
        aggregate.append(row)
    return pd.DataFrame(groups), pairs, pd.DataFrame(aggregate)


def verify_choices(out, decisions):
    if len(decisions) != 9 or decisions.duplicated(["fold", "seed", "method"]).any():
        raise ValueError("Expected all nine new training-only decisions.")
    if set(decisions.method) != {"MSE_RankSim"}:
        raise ValueError("The new decision table must not relabel old MSE decisions as new fits.")
    receipts = []
    for row in decisions.itertuples(index=False):
        path = out/f"fold_{row.fold}"/"inner"/f"seed_{row.seed}"/"MSE_RankSim"/"training_history.csv"
        history = csv(path)
        if len(history) != 200 or not np.array_equal(history.epoch, np.arange(1, 201)):
            raise ValueError("Expected every inner epoch, including unfavourable epochs.")
        values = history.inner_rmse_all.to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite inner validation curve.")
        epoch = int(values.argmin())+1
        if epoch != int(row.selected_epoch):
            raise ValueError("Choice differs from earliest exact inner overall RMSE minimum.")
        chosen = history.iloc[epoch-1]
        for name in ("inner_rmse_all", "inner_rmse_high", "inner_rmse_clean"):
            np.testing.assert_allclose(float(getattr(row, name)), float(chosen[name]), atol=1e-9, rtol=1e-12)
        receipts.append(dict(fold=row.fold, seed=int(row.seed), method=row.method,
                             selected_epoch=epoch, earliest_training_only_minimum_verified=True))
    return pd.DataFrame(receipts)


def paired_stage_decomposition(frames):
    """Exactly partition each paired overall squared-error change; zero fits."""
    rows, audits = [], []
    for fold in FOLDS:
        for policy in POLICIES:
            for seed in SEEDS:
                a, b = frames[fold, seed, "MSE_RankSim", policy], frames[fold, seed, "MSE", policy]
                y, lag = a.observed_pm25.to_numpy(float), a.observed_lag1.to_numpy(float)
                ea = a.predicted_pm25.to_numpy(float)-y
                eb = b.predicted_pm25.to_numpy(float)-y
                high, down, delta = y > 75, (lag > 75)&(y <= 75), y-lag
                masks = (("ordinary_nontransition", (y <= 75)&~down), ("transition_down", down),
                         ("high_rise", high&(delta > 0)), ("high_fall", high&(delta < 0)),
                         ("high_equal", high&(delta == 0)))
                coverage = np.zeros(len(y), dtype=int)
                contributions = []
                for stage, mask in masks:
                    coverage += mask
                    sa, sb = float(np.sum(ea[mask]**2)), float(np.sum(eb[mask]**2))
                    contribution = (sa-sb)/len(y)
                    contributions.append(contribution)
                    rows.append(dict(fold=fold, seed=seed, policy=policy, stage=stage,
                                     n_stage=int(mask.sum()), n_total=len(y), RankSim_SSE=sa, MSE_SSE=sb,
                                     difference_SSE=sa-sb, contribution_to_overall_MSE_change=contribution,
                                     RankSim_bias=float(ea[mask].mean()) if mask.any() else np.nan,
                                     MSE_bias=float(eb[mask].mean()) if mask.any() else np.nan))
                np.testing.assert_array_equal(coverage, np.ones(len(y), dtype=int))
                change = float(np.mean(ea**2)-np.mean(eb**2))
                error = abs(sum(contributions)-change)
                if error > 1e-9:
                    raise ValueError("Paired squared-error partition does not reproduce total change.")
                audits.append(dict(fold=fold, seed=seed, policy=policy, overall_MSE_change=change,
                                   partition_sum=float(sum(contributions)), absolute_error=error,
                                   disjoint_exhaustive_partition=True))
    return pd.DataFrame(rows), pd.DataFrame(audits)


def representation_probe(report):
    audit = js(PROBE/"diagnostic_audit.json")
    if (audit.get("status") != "passed" or not audit.get("input_files_unchanged") or
            audit.get("actual_new_fits") != 0 or audit.get("optimizer_parameter_updates") != 0 or
            not audit.get("every_query_date_within_own_outer_training_prefix")):
        raise ValueError("The training-prefix representation diagnostic has not passed its fixed-state audit.")
    means, pairs = csv(PROBE/"group_metrics_mean_sd.csv"), csv(PROBE/"paired_same_policy_differences.csv")
    sub = pairs.loc[pairs.policy.eq("selected")&pairs.group.eq("all")]
    if len(sub) != 9:
        raise ValueError("Expected all nine selected representation diagnostic pairs.")
    def row(fold, method, group):
        table = means.loc[means.fold.eq(fold)&means.method.eq(method)&means.policy.eq("selected")&means.group.eq(group)]
        if len(table) != 1:
            raise ValueError("Missing prespecified representation diagnostic group.")
        return table.iloc[0]
    source, target = row("main", "MSE", "all"), row("main", "MSE_RankSim", "all")
    rise_a, rise_b = row("main", "MSE", "high_rise"), row("main", "MSE_RankSim", "high_rise")
    improved = int((sub.delta_cross_set_rank_MSE < 0).sum())
    distances = int((sub.delta_neighbor_target_abs_distance < 0).sum())
    lines = ["## 固定内层表示诊断", "",
             f"在已冻结的内层检查点上，selected的{improved}/9个配对全日排序MSE下降，"
             f"{distances}/9个配对K20近邻标签绝对距离下降；主期排序MSE为"
             f"{fmt(source.cross_set_rank_MSE_mean, 5)}→{fmt(target.cross_set_rank_MSE_mean, 5)}，"
             "说明这一正则强度确实改变了浓度标签邻域。"
             f"但主期高值上涨点的近邻标签距离为{fmt(rise_a.neighbor_target_abs_distance_mean)}→"
             f"{fmt(rise_b.neighbor_target_abs_distance_mean)} μg·m⁻³，未同步改善；全日近邻方向不一致率"
             "仍约42%—45%。方向不一致率是近邻日变化符号的描述，绝不是模型的阶段分类错误率；"
             "同一浓度可来自上涨或回落，相近表示本身不必然错误，也不能据此推断必须分开阶段。"
             "排序MSE不同于浓度预测MSE、训练正则数值或化学相容性指标；上述内验证曾参与选轮，"
             "因此这里只能辅助解释表示关系变化，不能作为新的独立泛化证据。主要结论仍依据外层真实预测误差、"
             "转折误差、误报和峰时。诊断没有更新参数、调节强度或选择外层策略。", ""]
    save(report, "training_prefix_representation_group_mean_sd.csv", means)
    save(report, "training_prefix_representation_pairs.csv", pairs)
    dump(report/"training_prefix_representation_audit.json", audit)
    return lines


def figures(report, metrics, frames, summary):
    style()
    folder = report/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    mm, paths = 1/25.4, []
    fig, axes = plt.subplots(2, 3, figsize=(178*mm, 110*mm), sharex=True, sharey="col")
    fig.subplots_adjust(left=.12, right=.985, bottom=.10, top=.87, wspace=.26, hspace=.24)
    for i, policy in enumerate(POLICIES):
        for j, (metric, label) in enumerate((("rmse_high", "高值RMSE"), ("rmse_all", "整体RMSE"),
                                            ("rmse_clean", "普通日RMSE"))):
            ax = axes[i, j]
            for method, offset, marker in (("MSE", -.055, "o"), ("MSE_RankSim", .055, "s")):
                points, errors = [], []
                for fold in FOLDS:
                    row = summary.loc[summary.fold.eq(fold)&summary.policy.eq(policy)&summary.method.eq(method)].iloc[0]
                    points.append(row[metric+"_mean"])
                    errors.append(row[metric+"_sd"])
                ax.errorbar(np.arange(3)+offset, points, yerr=errors, marker=marker, ms=3.1,
                            ls="-" if method == "MSE" else "--", color=COLOR[method], lw=.8,
                            elinewidth=.6, capsize=1.5, label=MLABEL[method])
            ax.set_xticks(range(3), [FLABEL[fold] for fold in FOLDS], fontproperties=cjk(7))
            ax.set_xlim(-.3, 2.3)
            if i == 0:
                ax.set_title(label, fontproperties=cjk(8))
            if j == 0:
                ax.set_ylabel(PLABEL[policy]+"\nRMSE / (μg·m⁻³)", fontproperties=cjk(7))
            ax.text(.015, 1.025, f"({chr(97+i*3+j)})", transform=ax.transAxes, fontsize=7)
            axes_style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .99),
               ncol=2, prop=cjk(7))
    paths += save_figure(fig, folder, "Fig01_三期两策略MSE与RankSim误差")

    fixed = {(method, policy): frames["main", 42, method, policy] for policy in POLICIES for method in METHODS}
    low = min(0., min(float(f.predicted_pm25.min()) for f in fixed.values()))
    upper = max(250., np.ceil(max(float(f[["observed_pm25", "predicted_pm25"]].max().max()) for f in fixed.values())/50)*50)
    lower = np.floor(low/50)*50
    fig, axes = plt.subplots(2, 2, figsize=(166*mm, 156*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.115, right=.985, bottom=.15, top=.93, wspace=.19, hspace=.20)
    for i, policy in enumerate(POLICIES):
        for j, method in enumerate(METHODS):
            ax, frame = axes[i, j], fixed[method, policy]
            high = frame.observed_pm25 > 75
            ax.plot([lower, upper], [lower, upper], color="black", ls=(0, (4, 3)), lw=.8)
            ax.scatter(frame.loc[~high, "observed_pm25"], frame.loc[~high, "predicted_pm25"],
                       s=6, color="#AAAAAA", edgecolors="none", alpha=.6)
            ax.scatter(frame.loc[high, "observed_pm25"], frame.loc[high, "predicted_pm25"],
                       s=17, facecolors="none", edgecolors="black", linewidths=.65)
            row = metrics.loc[metrics.fold.eq("main")&metrics.seed.eq(42)&metrics.method.eq(method)&metrics.policy.eq(policy)].iloc[0]
            ax.text(.04, .96, "R² = "+fmt(row.r2, 3)+"\nRMSE = "+fmt(row.rmse_all)+"\n高值 = "+fmt(row.rmse_high),
                    transform=ax.transAxes, va="top", fontproperties=cjk(6.8))
            ax.set_title(f"({chr(97+i*2+j)}) "+MLABEL[method]+" · "+PLABEL[policy], fontproperties=cjk(7.5), pad=5)
            if j == 0:
                ax.set_ylabel("估计浓度 / (μg·m⁻³)", fontproperties=cjk(7.5))
            if i == 1:
                ax.set_xlabel("观测浓度 / (μg·m⁻³)", fontproperties=cjk(7.5))
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_xticks(np.arange(lower, upper+.1, 50 if upper-lower <= 300 else 100))
            ax.set_yticks(ax.get_xticks())
            ax.set_aspect("equal", adjustable="box")
            axes_style(ax)
    handles = [Line2D([], [], marker="o", ls="none", color="#AAAAAA", ms=3.5, label="观测值 ≤75"),
               Line2D([], [], marker="o", ls="none", mfc="none", mec="black", ms=4, label="观测值 >75"),
               Line2D([], [], color="black", ls=(0, (4, 3)), lw=.8, label="1∶1线")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .025), ncol=3, prop=cjk(7))
    paths += save_figure(fig, folder, "Fig02_主期seed42两策略散点")

    fig, axes = plt.subplots(1, 2, figsize=(178*mm, 79*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.985, bottom=.20, top=.80, wspace=.16)
    window_rows, all_values = [], []
    for ax, policy in zip(axes, POLICIES):
        truth = fixed["MSE", policy].loc[lambda f: f.date.between("2023-01-05", "2023-01-15")]
        if len(truth) != 11:
            raise ValueError("Fixed process window is incomplete.")
        ax.plot(truth.date, truth.observed_pm25, color="black", marker="o", ms=2.7, lw=1.1, label="观测")
        all_values.extend(truth.observed_pm25.tolist())
        for method, marker, ls in (("MSE", "s", "--"), ("MSE_RankSim", "^", "-")):
            sub = fixed[method, policy].loc[lambda f: f.date.between("2023-01-05", "2023-01-15")]
            ax.plot(sub.date, sub.predicted_pm25, color=COLOR[method], marker=marker, ls=ls,
                    ms=2.6, lw=.9, label=MLABEL[method])
            all_values.extend(sub.predicted_pm25.tolist())
            window_rows.extend(dict(date=str(r.date.date()), seed=42, method=method, policy=policy,
                                    observed_pm25=float(r.observed_pm25), predicted_pm25=float(r.predicted_pm25))
                               for r in sub.itertuples(index=False))
        ax.set_title(PLABEL[policy], loc="left", fontproperties=cjk(8))
        ax.set_xlim(pd.Timestamp("2023-01-04 12:00"), pd.Timestamp("2023-01-15 12:00"))
        ax.set_xticks(pd.to_datetime(["2023-01-05", "2023-01-10", "2023-01-15"]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_xlabel("日期（2023年）", fontproperties=cjk(7.5))
        axes_style(ax)
    axes[0].set_ylabel("PM₂.₅ / (μg·m⁻³)")
    axes[0].set_ylim(min(0., np.floor(min(all_values)/50)*50), max(250., np.ceil(max(all_values)/50)*50))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.55, .99),
               ncol=3, prop=cjk(7))
    paths += save_figure(fig, folder, "Fig03_主期seed42固定Jan05至15过程")
    save(report, "Fig03_固定窗口绘图数据.csv", pd.DataFrame(window_rows))

    fig, axes = plt.subplots(2, 2, figsize=(170*mm, 124*mm), sharey="col")
    fig.subplots_adjust(left=.115, right=.985, bottom=.10, top=.86, wspace=.27, hspace=.27)
    main = metrics.loc[metrics.fold.eq("main")]
    truth = float(main.peak_observed.iloc[0])
    for i, policy in enumerate(POLICIES):
        ax = axes[i, 0]
        ax.axhline(truth, color="black", ls=(0, (4, 3)), lw=.8)
        for method, offset, marker in (("MSE", -.06, "o"), ("MSE_RankSim", .06, "s")):
            for j, seed in enumerate(SEEDS):
                row = main.loc[main.seed.eq(seed)&main.method.eq(method)&main.policy.eq(policy)].iloc[0]
                ax.scatter(j+offset, row.peak_prediction, color=COLOR[method], marker=marker, s=20)
        ax.set_xticks(range(3), [str(s) for s in SEEDS])
        ax.set_xlim(-.4, 2.4)
        ax.set_ylim(0, max(250., np.ceil(main.peak_prediction.max()/50)*50))
        ax.set_ylabel(PLABEL[policy]+"\n峰日估计 / (μg·m⁻³)", fontproperties=cjk(7))
        if i == 0:
            ax.set_title("主期实际峰日（三seed）", fontproperties=cjk(8))
        if i == 1:
            ax.set_xlabel("Seed")
        axes_style(ax)
        ax = axes[i, 1]
        for method, offset, marker in (("MSE", -.055, "o"), ("MSE_RankSim", .055, "s")):
            sub = [summary.loc[summary.fold.eq(f)&summary.method.eq(method)&summary.policy.eq(policy)].iloc[0] for f in FOLDS]
            ax.errorbar(np.arange(3)+offset, [r.rmse_transition_down_mean for r in sub],
                        yerr=[r.rmse_transition_down_sd for r in sub], marker=marker, ms=3.1,
                        ls="-" if method == "MSE" else "--", color=COLOR[method], lw=.8, capsize=1.5, label=MLABEL[method])
        ax.set_xticks(range(3), [FLABEL[f] for f in FOLDS], fontproperties=cjk(7))
        ax.set_xlim(-.3, 2.3)
        ax.set_ylabel("转折日RMSE / (μg·m⁻³)", fontproperties=cjk(7))
        if i == 0:
            ax.set_title("昨日>75、今日≤75", fontproperties=cjk(8))
        axes_style(ax)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    handles += [Line2D([], [], color="black", ls=(0, (4, 3)), lw=.8)]
    labels += ["主期观测峰值 "+fmt(truth, 1)]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.55, .99), ncol=3, prop=cjk(6.7))
    paths += save_figure(fig, folder, "Fig04_三seed主峰与消散转折误差")
    return paths


def write_markdown(report, metrics, summary, pairs, aggregate, decisions, background, stages, probe_lines):
    selected = pairs.loc[pairs.policy.eq("selected")]
    strict = int(selected.strict_guard_passed.sum())
    ordinary = int(selected.difference_rmse_clean.gt(1e-10).sum())
    lines = ["# MSE＋RankSim：训练内时间验证对照", "",
             "本轮在共同非负输出的26变量MLP上加入训练样本关系的排序正则，保留MSE预测目标。"
             "新方法与旧MSE使用相同的输入、缩放、可学习初态参数、批次顺序、200轮训练上限和内层选轮次规则。"
             "各自按训练内整体RMSE的最早精确最小值冻结epoch；因目标不同，selected epoch可以不同。"
             "固定200轮与selected均保留，不根据外层结果换seed或策略。具体正则参数与实现适配以冻结protocol及代码为准。", "",
             "ρ=0.1只用于训练初态的编码器梯度尺度校准，并不意味着RankSim在训练全过程占梯度或总损失的10%。"
             "online RankSim值受不同batch与去重后样本关系影响，不能凭其跨epoch曲线下降就断言表示几何得到改善。", "",
             "方法来源：[RankSim原论文及出版页面](https://proceedings.mlr.press/v162/gong22a.html)。"
             "本轮检验的是其表示关系正则在本站点日尺度任务中的效果，论文原有任务成绩不能直接迁移为本项目结论。", "",
             "新增18次拟合：9次内层与9条完整外层轨迹。每条外层轨迹保存selected和fixed200两个状态，"
             "不是另外9次拟合。旧MSE结果只复用，共36组外层评价。"
             "这是RankSim在本项目上的适配，不能称为原论文完整复现或新的化学机理。", "",
             f"selected策略有{strict}/9个逐seed配对满足高值RMSE下降且整体/普通日RMSE均不升；"
             f"普通日RMSE上升{ordinary}/9组。所有时期、seed与固定轮次结果均在下表及CSV保留。", "",
             "预先指定的selected是主要评价，fixed200只作辅助对照，不因其局部结果较好而改换主要规则。"]
    if strict < len(selected):
        lines += ["当前没有形成跨时期、seed同时兼顾高值与普通日的稳定收益，本轮不替换现有MSE基线。"
                  "表示排序改善与预测精度改善需要分别判断，不能以正则已经改变邻域来替代外层误差证据。", ""]
    lines += ["## 全部均值与SD", "",
             "各模型分别算指标，再取3个seed的均值±样本SD，单位μg·m⁻³。seed不是独立数据集，"
             "SD不能解释为跨地区或独立测试的不确定性。高值为观测>75，普通日≤75。", "",
             "|时期|轮次规则|方法|整体RMSE|高值RMSE|普通日RMSE|消散转折RMSE|",
             "|---|---|---|---:|---:|---:|---:|"]
    for r in summary.itertuples(index=False):
        values = [fmt(getattr(r, key+"_mean"))+" ± "+fmt(getattr(r, key+"_sd"))
                  for key in ("rmse_all", "rmse_high", "rmse_clean", "rmse_transition_down")]
        lines.append(f"|{FLABEL[r.fold]}|{PLABEL[r.policy]}|{MLABEL[r.method]}|"+"|".join(values)+"|")
    lines += ["", "消散转折日固定定义为昨日观测>75、今日观测≤75，属于普通日的一个子集。"
              "它用于诊断延迟回落，定义没有按新方法结果调整。", "",
              "## 同轮次规则下的配对差值", "", "差值=MSE＋RankSim−MSE，负数表示该项误差减少。"
              "每个方法的selected来自自己的冻结内层选择；fixed200是共同固定轮次对照。", "",
              "|时期|轮次规则|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|Δ转折RMSE|严格通过seed数|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in aggregate.itertuples(index=False):
        values = [fmt(getattr(r, "difference_"+key+"_mean"))
                  for key in ("rmse_all", "rmse_high", "rmse_clean", "rmse_transition_down")]
        lines.append(f"|{FLABEL[r.fold]}|{PLABEL[r.policy]}|"+"|".join(values)+f"|{r.strict_guard_passed}/3|")
    lines += ["", "严格条件只是已见日期上的点估计判据，不自动代表显著、可部署或盲测验证。"
              "两种轮次规则来自同一训练轨迹，不是独立重复。", "",
              "## 主期selected的误差来源", "",
              "下表将全部日期分成互斥且完备的5组。贡献=该组新增平方误差/全期样本量，"
              "单位(μg·m⁻³)²，3个seed取均值；负数表示减少。各组贡献之和严格等于整体MSE的变化，"
              "不能直接相加为RMSE变化。", "",
              "|组别|日期数|对整体MSE变化的贡献|", "|---|---:|---:|"]
    slabel = {"ordinary_nontransition": "普通日（不含消散转折）", "transition_down": "消散转折日",
              "high_rise": "高值上涨日", "high_fall": "高值回落日", "high_equal": "高值持平日"}
    main_stages = stages.loc[stages.fold.eq("main")&stages.policy.eq("selected")]
    for stage, label in slabel.items():
        sub = main_stages.loc[main_stages.stage.eq(stage)]
        lines.append(f"|{label}|{int(sub.n_stage.iloc[0])}|{fmt(sub.contribution_to_overall_MSE_change.mean())}|")
    lines += ["", "全部18个配对的分组平方误差、总和核验均保留在CSV。", "",
              "## 高值上涨、回落及误报", "",
              "|时期|轮次规则|方法|高值上涨RMSE|高值回落RMSE|误报数均值|漏报数均值|转折日偏差|",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summary.itertuples(index=False):
        values = [fmt(getattr(r, key+"_mean")) for key in
                  ("rmse_high_rise", "rmse_high_fall", "false_alarm_count", "missed_high_count", "bias_transition_down")]
        lines.append(f"|{FLABEL[r.fold]}|{PLABEL[r.policy]}|{MLABEL[r.method]}|"+"|".join(values)+"|")
    lines += ["", "高值上涨/回落按今日观测与昨日观测之差的正负划分。偏差=预测−观测；"
              "转折日正偏差表示消散后仍偏高。误报为观测≤75且预测>75，漏报为观测>75且预测≤75。", "",
              "## 主期峰幅与峰时：全部seed", "",
              "主期实际峰日为2023年1月10日，观测231.2。峰日估计与全期最大预测分别列出，不以单个seed代表总体。", "",
              "|轮次规则|seed|方法|实际峰日估计|全期最大预测|最大预测日期|相对观测峰日天数|",
              "|---|---:|---|---:|---:|---|---:|"]
    for r in metrics.loc[metrics.fold.eq("main")].sort_values(["policy", "seed", "method"]).itertuples(index=False):
        lines.append(f"|{PLABEL[r.policy]}|{r.seed}|{MLABEL[r.method]}|{fmt(r.peak_prediction)}|"
                     f"{fmt(r.maximum_prediction)}|{r.maximum_prediction_date}|{r.global_peak_date_offset_days}|")
    lines += ["", "## 新增方法的冻结epoch", "",
              "|时期|seed|epoch|内层整体RMSE|内层高值RMSE|内层普通日RMSE|",
              "|---|---:|---:|---:|---:|---:|"]
    for r in decisions.itertuples(index=False):
        lines.append(f"|{FLABEL[r.fold]}|{r.seed}|{r.selected_epoch}|{fmt(r.inner_rmse_all)}|"
                     f"{fmt(r.inner_rmse_high)}|{fmt(r.inner_rmse_clean)}|")
    lines += ["", "内层验证365天、前留7天间隔；标准化与输出链接参考只由对应拟合前缀确定。"
              "外层重新从相同随机初态训练完整前缀，在冻结epoch保存状态，不复用内层权重。"
              "MSE基线沿用上一轮已冻结选择，不重新以本轮外层结果调整。", ""]
    lines += probe_lines
    if background is not None:
        lines += ["## 已有38变量流程背景", "", "输入、模型和组合组件不同，下表只提供项目背景，不能作本轮排序正则的匹配归因。", "",
                  "|时期|旧数据臂|整体RMSE|高值RMSE|普通日RMSE|", "|---|---|---:|---:|---:|"]
        labels = {"real_only": "真实数据", "bootstrap": "重采样", "parent_epoch100": "既有约束GAN"}
        for r in background.itertuples(index=False):
            lines.append(f"|{FLABEL[r.fold]}|{labels.get(r.arm, r.arm)}|{fmt(r.rmse_all_mean)}|"
                         f"{fmt(r.rmse_high_mean)}|{fmt(r.rmse_clean_mean)}|")
        lines += ["", "旧真实数据臂的3个展示seed位置只对应1次实际拟合。", ""]
    lines += ["## 解释边界", "",
              "图1展示全部时期均值与seed离散度；图2、图3固定主期seed42，过程窗口固定为2023年1月5—15日，"
              "两种轮次规则都展示。图4保留全部3个seed的实际峰日估计及三期消散转折误差。"
              "没有按新结果挑选有利seed、过程窗口或轮次策略。", "",
              "本轮无GAN、无新增合成样本。非负链接只约束浓度取值域，RankSim只约束表示关系，"
              "两者都不是化学守恒或输送反应方程。当前任务使用当日环境及截至前日观测历史作当日估计，"
              "并非多日自由递推预报。数据按用户指定使用最终插补版本；本轮不能认证上游CTGAN的独立性。", "",
              "同城时段与训练前缀存在嵌套，这些外层日期已被多轮查看，属于探索性评价。"
              "没有读取2023年9月之后新数值，不能称为新盲测；正则是否改善物化相容性仍须单独对照检验。", ""]
    (report/"完整结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    completion = js(out/"run_complete.json")
    if not completion.get("completed"):
        raise ValueError("Wait until all prespecified fits and predictions are complete.")
    metrics = csv(out/"validation_metrics.csv")
    expected = {(f, s, m, p) for f in FOLDS for s in SEEDS for m in METHODS for p in POLICIES}
    actual = set(metrics[["fold", "seed", "method", "policy"]].itertuples(index=False, name=None))
    if len(metrics) != 36 or actual != expected:
        raise ValueError("All36 evaluations, including all reused MSE baselines, must be retained.")
    decisions, fits = csv(out/"epoch_decisions.csv"), csv(out/"model_fit_counts.csv")
    if len(fits) != 18 or int(fits.actual_new_fits.sum()) != 18 or fits.stage.value_counts().to_dict() != {"inner": 9, "outer": 9}:
        raise ValueError("Expected nine inner plus nine outer actual new fits.")
    metrics, frames, recomputation = recompute_metrics(metrics, out)
    summary, pairs, aggregate = summaries_and_pairs(metrics)
    choices = verify_choices(out, decisions)
    stages, stage_audit = paired_stage_decomposition(frames)
    report = out/"report"
    report.mkdir(parents=True, exist_ok=True)
    for name, table in (("validation_per_seed.csv", metrics), ("group_mean_sd.csv", summary),
                        ("matched_contrasts_per_seed.csv", pairs), ("matched_contrasts_mean_sd.csv", aggregate),
                        ("epoch_decisions.csv", decisions), ("epoch_selection_recomputation.csv", choices),
                        ("prediction_metric_recomputation.csv", recomputation), ("actual_fit_inventory.csv", fits),
                        ("paired_stage_SSE_decomposition.csv", stages), ("paired_stage_SSE_audit.csv", stage_audit)):
        save(report, name, table)
    cols = ["fold", "seed", "method", "policy", "false_alarm_count", "missed_high_count", "n_negative_prediction",
            "n_transition_down", "rmse_transition_down", "mae_transition_down", "bias_transition_down",
            "peak_date", "peak_observed", "peak_prediction", "maximum_prediction", "maximum_prediction_date",
            "global_peak_date_offset_days"]
    save(report, "peak_transition_false_alarm_per_seed.csv", metrics[cols])
    background = None
    if BACKGROUND.is_file():
        background = csv(BACKGROUND)
        background = background.loc[background["mode"].eq("delta_q75")&background.fold.isin(FOLDS)].copy()
        save(report, "context_38_features_not_matched.csv", background)
    probe_lines = representation_probe(report)
    artifacts = figures(report, metrics, frames, summary)
    write_markdown(report, metrics, summary, pairs, aggregate, decisions, background, stages, probe_lines)
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise RuntimeError(f"Report input changed during generation: {path}")
    receipt = dict(verified=True, actual_new_fits=0, models_loaded=0, GAN_forward_calls=0, raw_data_files_read=0,
                   prediction_files_checked=len(frames), maximum_metric_recomputation_error=float(recomputation.maximum_metric_error.max()),
                   summary_rows=len(summary), paired_rows=len(pairs), contrast_summary_rows=len(aggregate),
                   paired_stage_rows=len(stages), maximum_stage_partition_error=float(stage_audit.absolute_error.max()),
                   training_only_epoch_decisions_rechecked=len(choices), selected_states_are_not_new_fits=True,
                   network_fits_in_experiment=18, baseline_predictions_reused=18, fixed_plot_seed=42,
                   fixed_process_window=["2023-01-05", "2023-01-15"], outer_results_not_used_for_selection=True,
                   input_sha256=HASHES, figure_paths=artifacts,
                   output_sha256={str(p): sha(p) for p in report.rglob("*") if p.is_file() and p.name != "report_integrity_audit.json"})
    dump(report/"report_integrity_audit.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("verified", "actual_new_fits", "prediction_files_checked", "summary_rows", "paired_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
