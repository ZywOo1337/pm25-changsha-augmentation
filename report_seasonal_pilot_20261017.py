"""Zero-fit report for the frozen six-arm, inner-only seasonal GAN pilot.

Reads saved CSV/JSON outcomes only.  No source measurement table, checkpoint,
model, training array, or generator is opened.  Missing/failed seeds remain
explicit and cannot become favourable survivor-only group means.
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
DEFAULT_OUT = ROOT / "outputs/seasonal_hybrid_pilot_20261017"
SEEDS = (42, 2026, 3407)
ARMS = tuple("ABCDEF")
POLICIES = ("selected", "fixed200")
LABEL = {"A": "真实数据", "B": "匹配重采样", "C": "GAN", "D": "GAN＋关联约束",
         "E": "季节GAN", "F": "季节GAN＋关联约束"}
COLORS = {"A": "#0072B2", "B": "#999999", "C": "#56B4E9", "D": "#009E73",
          "E": "#E69F00", "F": "#D55E00"}
RMSES = ("rmse_all", "rmse_high", "rmse_clean", "rmse_transition_down")
RLABEL = {"rmse_all": "整体", "rmse_high": "高值日", "rmse_clean": "普通日",
          "rmse_transition_down": "消散转折日"}
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() not in (".csv", ".json", ".py") or path.name == "supplied_data.csv":
        raise ValueError(f"Report may only read saved outcome CSV/JSON and code hashes: {path}")
    value = sha(path)
    if str(path) in HASHES and HASHES[str(path)] != value:
        raise RuntimeError(f"Report input changed: {path}")
    HASHES[str(path)] = value
    return path


def read_csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def read_json(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save(folder, name, frame):
    frame.to_csv(folder / name, index=False, encoding="utf-8-sig")


def fmt(value, decimals=2):
    return "—" if pd.isna(value) else f"{float(value):.{decimals}f}"


def arm_code(value):
    value = str(value)
    if value[:1] not in ARMS:
        raise ValueError(f"Unknown experimental arm: {value}")
    return value[0]


def boolean(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).lower() in ("true", "1", "yes"):
        return True
    if str(value).lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Unspecified qualification value: {value}")


def normalise_arms(frame):
    frame = frame.copy()
    frame["arm_saved"] = frame.arm
    frame["arm"] = frame.arm.map(arm_code)
    if "seed" in frame:
        frame["seed"] = frame.seed.astype(int)
        if not frame.seed.isin(SEEDS).all():
            raise ValueError("Unexpected seed: the report cannot select a favourable subset.")
    return frame


def recompute_predictions(out, metrics):
    frames, rows, checks = {}, [], []
    mandatory = {"seed", "arm", "policy", "prediction_path", *RMSES}
    if not mandatory.issubset(metrics):
        raise ValueError(f"Missing saved prediction metadata: {sorted(mandatory - set(metrics))}")
    if metrics.duplicated(["seed", "arm", "policy"]).any():
        raise ValueError("Duplicate seed/arm/policy evaluations.")
    for row in metrics.to_dict("records"):
        seed, arm, policy = int(row["seed"]), row["arm"], row["policy"]
        if policy not in POLICIES:
            raise ValueError(f"Unexpected epoch policy: {policy}")
        path = Path(row["prediction_path"])
        if not path.is_absolute():
            path = out / path
        path = path.resolve()
        if not path.is_relative_to(out):
            raise ValueError("Only predictions from this pilot may enter its matched comparisons.")
        frame = read_csv(path)
        frame["date"] = pd.to_datetime(frame.date)
        expected_dates = pd.date_range("2021-03-01", "2022-02-28", freq="D")
        if not np.array_equal(frame.date.to_numpy(), expected_dates.to_numpy()):
            raise ValueError("This report is restricted to the fixed 365-day inner screening period.")
        y, p, lag = (frame[name].to_numpy(float) for name in
                     ("observed_pm25", "predicted_pm25", "observed_lag1"))
        if not np.isfinite(np.column_stack((y, p, lag))).all() or (p < 0).any():
            raise ValueError("Nonfinite or negative predictions cannot be silently omitted.")
        error, high, delta = p - y, y > 75, y - lag
        values = {"n": len(y), "rmse_all": float(np.sqrt(np.mean(error**2))),
                  "mae": float(np.mean(abs(error))), "bias_all": float(np.mean(error)),
                  "r2": float(1 - np.sum(error**2) / np.sum((y - y.mean())**2)),
                  "false_alarm_count": int(((p > 75) & ~high).sum()),
                  "missed_high_count": int(((p <= 75) & high).sum()),
                  "n_negative_prediction": int((p < 0).sum())}
        for name, mask in (("high", high), ("clean", ~high), ("gt115", y > 115),
                           ("gt150", y > 150), ("high_rise", high & (delta > 0)),
                           ("high_fall", high & (delta < 0)),
                           ("transition_down", (lag > 75) & ~high)):
            residual = error[mask]
            values["n_" + name] = int(mask.sum())
            values["rmse_" + name] = float(np.sqrt(np.mean(residual**2))) if len(residual) else np.nan
            values["mae_" + name] = float(np.mean(abs(residual))) if len(residual) else np.nan
            values["bias_" + name] = float(np.mean(residual)) if len(residual) else np.nan
        peak, pred_peak = int(y.argmax()), int(p.argmax())
        values.update(peak_observed=float(y[peak]), peak_prediction=float(p[peak]),
                      maximum_prediction=float(p[pred_peak]),
                      global_peak_date_offset_days=int((frame.date.iloc[pred_peak] - frame.date.iloc[peak]).days))
        maximum_error = 0.
        for key, expected in values.items():
            if key not in row:
                continue
            actual = float(row[key])
            if pd.isna(expected):
                if not pd.isna(actual):
                    raise ValueError(f"Saved metric for empty subgroup: {key}")
            elif not np.isfinite(actual) or not np.isclose(actual, expected, rtol=1e-10, atol=1e-9):
                raise ValueError(f"Metric disagreement {seed}/{arm}/{policy}/{key}: {actual} vs {expected}")
            else:
                maximum_error = max(maximum_error, abs(actual - expected))
        row.update(values)
        row["peak_date"] = frame.date.iloc[peak].strftime("%Y-%m-%d")
        row["maximum_prediction_date"] = frame.date.iloc[pred_peak].strftime("%Y-%m-%d")
        rows.append(row)
        frames[seed, arm, policy] = frame
        checks.append({"seed": seed, "arm": arm, "policy": policy,
                       "prediction_path": str(path), "n": len(frame), "maximum_metric_error": maximum_error})
    reference = next(iter(frames.values()), None)
    for frame in frames.values():
        for name in ("date", "observed_pm25", "observed_lag1"):
            np.testing.assert_array_equal(frame[name], reference[name])
    return pd.DataFrame(rows), frames, pd.DataFrame(checks)


def qualification_map(generation):
    result = {(seed, arm): True for seed in SEEDS for arm in "AB"}
    if generation.duplicated(["seed", "arm"]).any():
        raise ValueError("Generation summary must have one full-budget row per arm/seed.")
    for row in generation.to_dict("records"):
        qualified = boolean(row["qualified"])
        if "quota_complete" in row:
            qualified = qualified and boolean(row["quota_complete"])
        result[int(row["seed"]), row["arm"]] = qualified
    for seed in SEEDS:
        for arm in "CDEF":
            result.setdefault((seed, arm), False)
    return result


def verify_epoch_decisions(metrics):
    rows = []
    for (seed, arm), subset in metrics.groupby(["seed", "arm"], sort=False):
        if set(subset.policy) != set(POLICIES) or len(subset) != 2:
            raise ValueError("Each completed predictor must retain both frozen checkpoint policies.")
        prediction_path = Path(subset.iloc[0].prediction_path).resolve()
        history = read_csv(prediction_path.parent.parent / "training_history.csv")
        if len(history) != 200 or not np.array_equal(history.epoch, np.arange(1, 201)):
            raise ValueError("Each actual MLP fit must keep its complete 200-epoch history.")
        first_minimum = int(np.argmin(history.rmse_all.to_numpy(float))) + 1
        for row in subset.to_dict("records"):
            epoch = int(row.get("epoch", row.get("epochs")))
            if epoch != (first_minimum if row["policy"] == "selected" else 200):
                raise ValueError("The report cannot reselect an epoch or change tie-breaking.")
            maximum_error = max(abs(float(history.iloc[epoch - 1][key]) - float(row[key])) for key in RMSES)
            if maximum_error > 1e-8:
                raise ValueError("Frozen checkpoint metrics disagree with saved trajectory history.")
            rows.append({"seed": int(seed), "arm": arm, "policy": row["policy"], "epoch": epoch,
                         "first_all_rmse_argmin": first_minimum, "maximum_metric_error": maximum_error})
    return pd.DataFrame(rows)


def verify_event_table(events, metrics, frames):
    if events is None:
        return pd.DataFrame()
    required = {"seed", "arm", "policy", "event_id", "observed_start", "observed_end",
                "observed_peak_date", "observed_peak", "prediction_at_observed_peak",
                "amplitude_error_at_observed_peak", "matched", "peak_offset_days"}
    if not required.issubset(events):
        raise ValueError(f"Missing whole-event bookkeeping columns: {sorted(required - set(events))}")
    checks = []
    for record in metrics.to_dict("records"):
        seed, arm, policy = int(record["seed"]), record["arm"], record["policy"]
        frame = frames[seed, arm, policy]
        y = frame.observed_pm25.to_numpy(float)
        p = frame.predicted_pm25.to_numpy(float)
        flag = y > 75
        starts = np.flatnonzero(flag & ~np.r_[False, flag[:-1]])
        ends = np.flatnonzero(flag & ~np.r_[flag[1:], False])
        subset = events.loc[events.seed.eq(seed) & events.arm.eq(arm) & events.policy.eq(policy)].sort_values("event_id")
        if len(subset) != len(starts) or not np.array_equal(subset.event_id, np.arange(len(starts))):
            raise ValueError("All true consecutive high-value runs, including missed events, must remain.")
        for row, start, end in zip(subset.to_dict("records"), starts, ends):
            peak = start + int(np.argmax(y[start:end + 1]))
            for key, expected in (("observed_start", frame.date.iloc[start]),
                                  ("observed_end", frame.date.iloc[end]),
                                  ("observed_peak_date", frame.date.iloc[peak])):
                if pd.Timestamp(row[key]) != expected:
                    raise ValueError(f"Whole-event date disagreement: {key}")
            for key, expected in (("observed_peak", y[peak]), ("prediction_at_observed_peak", p[peak]),
                                  ("amplitude_error_at_observed_peak", p[peak] - y[peak])):
                if not np.isclose(float(row[key]), expected, atol=1e-9, rtol=1e-10):
                    raise ValueError(f"Whole-event amplitude disagreement: {key}")
        matched = subset.matched.map(boolean).to_numpy(bool)
        offsets = subset.loc[matched, "peak_offset_days"].to_numpy(float)
        values = {"n_observed_events": len(subset), "n_matched_events": int(matched.sum()),
                  "n_missed_events": int((~matched).sum()),
                  "event_peak_amplitude_rmse": float(np.sqrt(np.mean(subset.amplitude_error_at_observed_peak**2))),
                  "matched_peak_time_absolute_error_sum": float(abs(offsets).sum()),
                  "matched_peak_time_mae": float(abs(offsets).mean()) if len(offsets) else np.nan}
        for key, expected in values.items():
            if key not in record:
                raise ValueError(f"Missing whole-event aggregate: {key}")
            if not np.isclose(float(record[key]), expected, atol=1e-9, rtol=1e-10, equal_nan=True):
                raise ValueError(f"Whole-event aggregate disagreement: {seed}/{arm}/{policy}/{key}")
        checks.append({"seed": seed, "arm": arm, "policy": policy, **values})
    if len(events) != sum(row["n_observed_events"] for row in checks):
        raise ValueError("Unexpected events outside completed prediction groups.")
    return pd.DataFrame(checks)


def verify_screening(screening, metrics, qualifications):
    index = metrics.set_index(["seed", "arm", "policy"])
    rows = []
    for saved in screening["results"]:
        seed = int(saved["seed"])
        qualified = qualifications.get((seed, "F"), False) and (seed, "F", "selected") in index.index
        requirements = {}
        if qualified:
            a, f = index.loc[seed, "A", "selected"], index.loc[seed, "F", "selected"]
            requirements = {"high_lower": bool(f.rmse_high < a.rmse_high),
                            "all_not_worse": bool(f.rmse_all <= a.rmse_all),
                            "clean_not_worse": bool(f.rmse_clean <= a.rmse_clean),
                            "transition_not_worse": bool(f.rmse_transition_down <= a.rmse_transition_down),
                            "event_amplitude_lower": bool(f.event_peak_amplitude_rmse < a.event_peak_amplitude_rmse),
                            "missed_events_not_more": bool(f.n_missed_events <= a.n_missed_events),
                            "event_time_total_error_not_more": bool(
                                f.matched_peak_time_absolute_error_sum <= a.matched_peak_time_absolute_error_sum)}
            if requirements != saved.get("requirements"):
                raise ValueError("Saved seven-part screening decision disagrees with frozen outcomes.")
        passed = bool(qualified and all(requirements.values()))
        if qualified != boolean(saved["qualified"]) or passed != boolean(saved["passed"]):
            raise ValueError("Saved screening status cannot be silently changed by the report.")
        rows.append({"seed": seed, "qualified": qualified, "passed": passed, **requirements})
    if set(row["seed"] for row in rows) != set(SEEDS) or len(rows) != 3:
        raise ValueError("Screening must keep every prespecified seed, including failures.")
    if bool(screening["all_three_passed"]) != all(row["passed"] for row in rows):
        raise ValueError("Saved overall screening decision disagrees.")
    return pd.DataFrame(rows)


def summarise(metrics, qualifications):
    numeric = [name for name in metrics.select_dtypes(include=np.number) if name not in
               {"seed", "epoch", "epochs", "selected_epoch", "actual_new_fits"}]
    rows = []
    for policy in POLICIES:
        for arm in ARMS:
            subset = metrics.loc[metrics.policy.eq(policy) & metrics.arm.eq(arm)]
            complete = (set(subset.seed) == set(SEEDS) and
                        all(qualifications.get((seed, arm), False) for seed in SEEDS))
            row = {"policy": policy, "arm": arm, "n_evaluated": len(subset), "n_expected": 3,
                   "qualification_applicable": arm != "A",
                   "n_qualified": sum(qualifications.get((seed, arm), False) for seed in SEEDS) if arm != "A" else np.nan,
                   "complete_three_seed_group": complete}
            for name in numeric:
                row[name + "_mean"] = float(subset[name].mean()) if complete else np.nan
                row[name + "_sd"] = float(subset[name].std(ddof=1)) if complete else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(metrics, qualifications):
    indexed = metrics.set_index(["seed", "arm", "policy"])
    # Each tuple is (label, signed terms). F-E-D+C is the descriptive interaction.
    definitions = [(f"{arm}-A", [(arm, 1), ("A", -1)]) for arm in "BCDEF"]
    definitions += [(f"{arm}-B", [(arm, 1), ("B", -1)]) for arm in "CDEF"]
    definitions += [("D-C", [("D", 1), ("C", -1)]), ("F-E", [("F", 1), ("E", -1)]),
                    ("E-C", [("E", 1), ("C", -1)]), ("F-D", [("F", 1), ("D", -1)]),
                    ("(F-E)-(D-C)", [("F", 1), ("E", -1), ("D", -1), ("C", 1)])]
    numeric = [name for name in metrics.select_dtypes(include=np.number) if name not in
               {"seed", "epoch", "epochs", "selected_epoch", "actual_new_fits"}]
    rows = []
    for policy in POLICIES:
        for label, terms in definitions:
            for seed in SEEDS:
                complete = all((seed, arm, policy) in indexed.index and
                               qualifications.get((seed, arm), False) for arm, _ in terms)
                row = {"seed": seed, "policy": policy, "contrast": label, "complete_pair": complete}
                for metric in numeric:
                    row["difference_" + metric] = (sum(coef * float(indexed.loc[seed, arm, policy][metric])
                                                          for arm, coef in terms) if complete else np.nan)
                is_direct = len(terms) == 2
                row["joint_four_metric_pass"] = bool(complete and is_direct and
                    row["difference_rmse_high"] < 0 and
                    all(row["difference_" + key] <= 0 for key in
                        ("rmse_all", "rmse_clean", "rmse_transition_down")))
                rows.append(row)
    pairs = pd.DataFrame(rows)
    groups = []
    for (policy, contrast), subset in pairs.groupby(["policy", "contrast"], sort=False):
        complete = len(subset) == 3 and subset.complete_pair.all()
        row = {"policy": policy, "contrast": contrast, "n_complete_pairs": int(subset.complete_pair.sum()),
               "complete_three_seed_contrast": bool(complete),
               "joint_four_metric_pass_count": int(subset.joint_four_metric_pass.sum())}
        for metric in numeric:
            key = "difference_" + metric
            row[key + "_mean"] = float(subset[key].mean()) if complete else np.nan
            row[key + "_sd"] = float(subset[key].std(ddof=1)) if complete else np.nan
        groups.append(row)
    return pairs, pd.DataFrame(groups)


def stages(frames):
    rows = []
    for policy in POLICIES:
        for seed in SEEDS:
            if (seed, "A", policy) not in frames:
                continue
            base = frames[seed, "A", policy]
            y, lag, b = (base[name].to_numpy(float) for name in
                         ("observed_pm25", "observed_lag1", "predicted_pm25"))
            masks = {"ordinary_nontransition": (y <= 75) & (lag <= 75),
                     "transition_down": (y <= 75) & (lag > 75),
                     "high_rise": (y > 75) & (y > lag),
                     "high_fall": (y > 75) & (y < lag),
                     "high_equal": (y > 75) & (y == lag)}
            np.testing.assert_array_equal(sum(mask.astype(int) for mask in masks.values()), np.ones(len(y)))
            for arm in "BCDEF":
                if (seed, arm, policy) not in frames:
                    continue
                p = frames[seed, arm, policy].predicted_pm25.to_numpy(float)
                delta_sse = (p - y)**2 - (b - y)**2
                contributions = []
                for stage, mask in masks.items():
                    contribution = float(delta_sse[mask].sum() / len(y))
                    contributions.append(contribution)
                    rows.append({"seed": seed, "arm": arm, "policy": policy, "stage": stage,
                                 "n_stage": int(mask.sum()), "difference_sse": float(delta_sse[mask].sum()),
                                 "contribution_to_overall_mse_change": contribution})
                if not np.isclose(sum(contributions), delta_sse.mean(), rtol=1e-12, atol=1e-10):
                    raise ValueError("Stage SSE contributions must sum to whole-period MSE change.")
    return pd.DataFrame(rows)


def unavailable(ax, message):
    ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes, fontproperties=cjk(8))


def figures(report, metrics, frames, summary, generation, qualifications):
    style()
    folder = report / "figures"
    folder.mkdir(exist_ok=True)
    paths = []
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.8), constrained_layout=True)
    comparison_arm = "F" if (42, "F", "selected") in frames and qualifications.get((42, "F"), False) else "B"
    shown_arms = ("A", comparison_arm)
    displayed = [frames[42, arm, "selected"] for arm in shown_arms if (42, arm, "selected") in frames]
    maxima = max((float(np.max(np.r_[f.observed_pm25, f.predicted_pm25])) for f in displayed), default=100.)
    maximum = max(100., 25. * np.ceil(maxima / 25.))
    for column, arm in enumerate(shown_arms):
        for row in range(2):
            ax = axes[row, column]
            axes_style(ax)
            ax.set_title(f"{'abcd'[row * 2 + column]}. {arm}  {LABEL[arm]}", loc="left", fontproperties=cjk(8))
        frame = frames.get((42, arm, "selected"))
        if frame is None or not qualifications.get((42, arm), False):
            for ax in axes[:, column]:
                unavailable(ax, "该seed未完成资格验收／预测")
            continue
        ax = axes[0, column]
        ax.plot(frame.date, frame.observed_pm25, color="#222222", label="观测", lw=.8)
        ax.plot(frame.date, frame.predicted_pm25, color=COLORS[arm], label="预测", lw=.8)
        ax.set(ylim=(0, maximum), xlim=(frame.date.min(), frame.date.max()))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.set_ylabel("PM₂.₅ / (μg·m⁻³)", fontproperties=cjk(8))
        ax.legend(loc="upper right", prop=cjk(7))
        ax = axes[1, column]
        high = frame.observed_pm25.gt(75)
        ax.scatter(frame.loc[~high, "observed_pm25"], frame.loc[~high, "predicted_pm25"],
                   s=9, color="#AAAAAA", alpha=.65, edgecolors="none")
        ax.scatter(frame.loc[high, "observed_pm25"], frame.loc[high, "predicted_pm25"],
                   s=18, facecolors="none", edgecolors=COLORS[arm], linewidths=.7)
        ax.plot([0, maximum], [0, maximum], "--", color="#222222", lw=.8)
        ax.set(xlim=(0, maximum), ylim=(0, maximum), aspect="equal")
        ax.set_xlabel("观测 / (μg·m⁻³)", fontproperties=cjk(8))
        ax.set_ylabel("预测 / (μg·m⁻³)", fontproperties=cjk(8))
        row = metrics.loc[metrics.seed.eq(42) & metrics.arm.eq(arm) & metrics.policy.eq("selected")].iloc[0]
        ax.text(.04, .95, f"RMSE = {row.rmse_all:.2f}\n高值RMSE = {row.rmse_high:.2f}",
                transform=ax.transAxes, va="top", fontproperties=cjk(7))
        ax.legend(handles=[Line2D([], [], color="#AAAAAA", marker="o", linestyle="none", markersize=3,
                                 label="观测≤75"),
                           Line2D([], [], color=COLORS[arm], marker="o", linestyle="none", markersize=3,
                                  markerfacecolor="none", label="观测>75"),
                           Line2D([], [], color="#222222", linestyle="--", linewidth=.8, label="1:1")],
                  loc="lower right", prop=cjk(6))
    caption = ("固定seed42；训练内选轮次；完整365天及全部散点" if comparison_arm == "F" else
               "固定seed42，仅A/B对照；F生成池未通过共同验收，未训练预测器")
    fig.supxlabel(caption, fontproperties=cjk(7))
    paths += save_figure(fig, folder, "Fig01_seed42_" + "".join(shown_arms) + "_观测预测与等轴散点")

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), constrained_layout=True)
    for i, (ax, metric) in enumerate(zip(axes.flat, RMSES)):
        axes_style(ax)
        ax.set_title(f"{'abcd'[i]}. {RLABEL[metric]}", loc="left", fontproperties=cjk(8))
        for x, arm in enumerate(ARMS):
            sub = metrics.loc[metrics.arm.eq(arm) & metrics.policy.eq("selected")].sort_values("seed")
            group = summary.loc[summary.arm.eq(arm) & summary.policy.eq("selected")].iloc[0]
            if bool(group.complete_three_seed_group):
                ax.errorbar(x, group[metric + "_mean"], yerr=group[metric + "_sd"],
                            fmt="o", color=COLORS[arm], capsize=3, ms=5, elinewidth=.8)
            else:
                ax.text(x, .03, "未拟合" if sub.empty else "未完整", transform=ax.get_xaxis_transform(),
                        ha="center", fontproperties=cjk(6))
            for j, seed in enumerate(SEEDS):
                point = sub.loc[sub.seed.eq(seed)]
                if len(point):
                    ax.scatter(x + (j - 1) * .12, float(point.iloc[0][metric]), s=8,
                               facecolors="none", edgecolors=COLORS[arm], linewidths=.65)
        ax.set_xticks(range(6), list(ARMS))
        ax.set_xlim(-.55, 5.55)
        available_values = metrics.loc[metrics.policy.eq("selected"), metric].dropna().to_numpy(float)
        upper_values = summary.loc[summary.policy.eq("selected"), metric + "_mean"] + summary.loc[
            summary.policy.eq("selected"), metric + "_sd"]
        maximum = max(float(np.max(available_values)) if len(available_values) else 1.,
                      float(upper_values.max()) if upper_values.notna().any() else 1.)
        ax.set_ylim(0, maximum * 1.12)
        ax.set_ylabel("RMSE / (μg·m⁻³)", fontproperties=cjk(8))
    fig.supxlabel("实心点：3seed均值±SD；空心点：每个seed；未完整臂不计算幸存均值", fontproperties=cjk(7))
    paths += save_figure(fig, folder, "Fig02_六臂误差_三seed完整汇总")

    # These aliases reflect explicit saved correlations, never infer them from signs.
    aliases = {
        "di": ("corr_pm_DI", "corr_pm_di", "corr_PM_DI", "di_correlation", "corr_di", "generated_corr_di", "corr_PM25_DI"),
        "ri": ("corr_pm_RI", "corr_pm_ri", "corr_PM_RI", "ri_correlation", "corr_ri", "generated_corr_ri", "corr_PM25_RI"),
    }
    corr_cols = {key: next((name for name in names if name in generation), None) for key, names in aliases.items()}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.7), constrained_layout=True)
    for ax in axes.flat:
        axes_style(ax)
    ax = axes[0, 0]
    ax.set_title("a. 生成配额", loc="left", fontproperties=cjk(8))
    for x, arm in enumerate("CDEF"):
        sub = generation.loc[generation.arm.eq(arm)]
        if set(sub.seed) == set(SEEDS):
            ax.bar(x - .15, sub.n_requested.mean(), width=.3, color="#CCCCCC")
            ax.bar(x + .15, sub.n_accepted.mean(), width=.3, color=COLORS[arm])
            for j, seed in enumerate(SEEDS):
                point = sub.loc[sub.seed.eq(seed)].iloc[0]
                ax.scatter(x + .15 + (j - 1) * .045, point.n_accepted, s=6, color="#222222")
        else:
            ax.text(x, .04, "记录不完整", transform=ax.get_xaxis_transform(), ha="center", fontproperties=cjk(6))
    ax.set_xticks(range(4), list("CDEF"))
    ax.set_ylabel("样本数／seed", fontproperties=cjk(8))
    ax.legend(handles=[Line2D([], [], color="#CCCCCC", lw=5, label="请求"),
                       Line2D([], [], color="#666666", lw=5, label="接受")], prop=cjk(7))
    ax = axes[0, 1]
    ax.set_title("b. 配额与共同验收通过", loc="left", fontproperties=cjk(8))
    for x, arm in enumerate("CDEF"):
        count = sum(qualifications.get((seed, arm), False) for seed in SEEDS)
        ax.bar(x, count, color=COLORS[arm], width=.5)
        ax.text(x, count + .1, str(count) + "/3", ha="center", va="bottom", fontproperties=cjk(7))
    ax.set_xticks(range(4), list("CDEF"))
    ax.set(ylim=(0, 3.4), yticks=(0, 1, 2, 3))
    ax.set_ylabel("通过seed数／3", fontproperties=cjk(8))
    for ax, key, title in ((axes[1, 0], "di", "c. 生成PM₂.₅与DI的相关"),
                           (axes[1, 1], "ri", "d. 生成PM₂.₅与RI代理的相关")):
        ax.set_title(title, loc="left", fontproperties=cjk(8))
        ax.axhline(0, color="#777777", lw=.6, ls="--")
        column = corr_cols[key]
        if column is None:
            unavailable(ax, "汇总未记录相关系数，见生成明细")
        else:
            for x, arm in enumerate("CDEF"):
                sub = generation.loc[generation.arm.eq(arm)]
                for j, seed in enumerate(SEEDS):
                    point = sub.loc[sub.seed.eq(seed)]
                    if len(point) and pd.notna(point.iloc[0][column]):
                        ax.scatter(x + (j - 1) * .12, float(point.iloc[0][column]),
                                   s=16, color=COLORS[arm], marker=("o", "s", "^")[j])
        ax.set_xticks(range(4), list("CDEF"))
        ax.set(ylim=(-1.05, 1.05), ylabel="Pearson r")
    axes[1, 0].legend(handles=[Line2D([], [], color="#333333", marker=marker, linestyle="none",
                                    markersize=3, label="seed" + str(seed))
                             for seed, marker in zip(SEEDS, ("o", "s", "^"))],
                       loc="upper right", fontsize=6)
    fig.supxlabel("共同验收不含DI/RI方向硬筛选；C/E不含关联软惩罚；所有臂均保留共同域约束", fontproperties=cjk(7))
    paths += save_figure(fig, folder, "Fig03_生成配额资格与关联")
    return paths, corr_cols


def write_markdown(report, completion, metrics, summary, pairs, aggregate, generation, fits, events, qualifications, gate, metadata):
    lines = ["# 季节条件与物化关联约束：训练内部先导实验", ""]
    GAN_qualified = sum(qualifications.get((seed, arm), False) for seed in SEEDS for arm in "CDEF")
    if GAN_qualified == 0:
        lines += ["**本轮首先卡在生成验收：12个GAN均完成训练，但12个生成池都未达到完整配额要求，"
                  "因此C—F均没有训练预测器。当前不能判断季节条件与物化关联约束组合能否改善高值精度或峰时。**", "",
                  f"实际新增GAN拟合{int(completion['actual_new_GAN_fits'])}次、预测器拟合"
                  f"{int(completion['actual_new_MLP_fits'])}次（仅A/B×3个seed），共"
                  f"{int(completion['actual_new_GAN_fits'] + completion['actual_new_MLP_fits'])}次拟合。"
                  "未使用部分配额池训练，未追加候选预算或修改验收阈值。", ""]
    lines += [
             "本轮只使用主训练期内部的前向留出：拟合截至2021年2月21日，隔7天，"
             "2021年3月1日至2022年2月28日共365天用于选轮次及候选判断。"
             "同一留出同时承担这两项作用，因此属于探索性内部筛选，不是独立测试。", "",
             "六臂共用26列输入、非负输出MSE预测器及200轮预算。selected是首个验证整体RMSE最小轮次，"
             "作为主要结果；fixed200是同一轨迹的辅助对照，不能看结果后切换主次。", "",
             "|臂|处理|", "|---|---|"]
    for arm in ARMS:
        lines.append(f"|{arm}|{LABEL[arm]}|")
    lines += ["", "C/E只是不含DI、RI关联软惩罚，仍保留共同物理域、派生定义及峰值设置。"
              "D/F增加同一种全局DI/RI关联软惩罚；E/F增加同一种季节生成条件。"
              "这些经验代理关系不能等同于化学守恒或完整源汇输送方程。", "", "## 实际训练和资格", ""]
    if "gan_metadata" in metadata:
        meta = metadata["gan_metadata"]
        lines += [f"真实训练终点{int(meta['n_real'])}行；每个扩充臂请求{int(meta['n_requested'])}行。"
                  "合成样本权重为0.25，所有B—F臂共享来源配额与预算。"
                  "10—3月／4—9月的真实训练终点数分别为"
                  + "／".join(str(int(n)) for n in meta.get("season_counts", [])) + "。",
                  f"辅助样本的总有效权重为{fmt(.25 * meta['n_requested'])}，"
                  f"相对{int(meta['n_real'])}行真实训练样本约{fmt(100 * .25 * meta['n_requested'] / meta['n_real'])}%。"
                  "本轮GAN臂尚未进入预测评估，不能评价其预测收益；后续该保守预算即使没有收益，"
                  "也只能评价相应配方与预算，不能推断所有GAN扩充均无效。", ""]
    if "AP_bridge" in metadata and "AP_patent_reference" in metadata:
        bridge = metadata["AP_bridge"]
        original = metadata["AP_patent_reference"].get("clustering", {})
        lines += [f"桥接AP有{int(bridge['n_clusters'])}类，B={fmt(bridge['B'], 4)}；"
                  f"专利筛选特征分支B={fmt(original.get('B', np.nan), 4)}。"
                  "原规则B<0.6未触发时不扩充；本轮C—F是另行标明的强制扩充研究臂。", ""]
    counts = fits.groupby("fit_type").actual_new_fits.sum().to_dict()
    lines.append("本轮实际拟合：" + "，".join(f"{kind} {int(number)}次" for kind, number in counts.items()) +
                 "。计划为12次GAN和18次预测器；实际数以拟合清单为准，失败尝试也保留记账。"
                 "选定轮次和固定200轮来自同一次拟合，不能记成两次训练。")
    lines += ["", "|臂|完整预测seed数（selected）|配额与资格通过seed数|可计算完整三seed均值|",
              "|---|---:|---:|---|"]
    for row in summary.loc[summary.policy.eq("selected")].itertuples(index=False):
        qualified = str(int(row.n_qualified)) + "/3" if row.qualification_applicable else "不适用（无扩充）"
        lines.append(f"|{row.arm}|{row.n_evaluated}/3|{qualified}|{'是' if row.complete_three_seed_group else '否'}|")
    lines += ["", "不完整臂不以通过的seed重新计算有利均值；所有已产生预测和失败记录保留在CSV。", "",
              "qualified仅表示完整配额及共同变量域、派生恒等式、AP类别、历史包络和峰值验收通过。"
              "共同验收没有DI/RI相关方向硬筛选，不能把qualified解释成DI负相关、RI正相关已通过。"
              "D/F的协方差软惩罚作用在自然训练批次；按AP配额接受的合成池分布不同，"
              "因此其最终DI/RI方向必须另看实测记录。预测筛选通过也不能认证化学机制成立。", "",
              ]
    if "softpeak_positive_adversarial_batches" in fits:
        lines += ["共同峰值软惩罚的对抗训练活性单独记录如下。正值批次数为0表示该组对抗阶段"
                  "没有观测到该项正惩罚；共同设置存在不等于实际起作用。"
                  "本轮主要检验季节条件与DI/RI关联惩罚，不能将组间收益归因于已证明有效的峰值软惩罚。", "",
                  "|seed|GAN臂|状态|生成器更新|判别器更新|峰值软惩罚为正的对抗批次数|",
                  "|---:|---|---|---:|---:|---:|"]
        for row in fits.loc[fits.fit_type.eq("GAN")].sort_values(["seed", "arm"]).to_dict("records"):
            values = ["—" if pd.isna(row.get(key, np.nan)) else str(int(row[key])) for key in
                      ("generator_updates", "critic_updates", "softpeak_positive_adversarial_batches")]
            lines.append(f"|{int(row['seed'])}|{row['arm']}|{row['status']}|" + "|".join(values) + "|")
        lines += [""]
    lines += ["## 六臂完整均值与SD", "", "各seed分别算RMSE，再取均值±样本SD，单位μg·m⁻³。"
              "3个seed共享同一组日期，SD只是初始化／采样波动，不是3份独立数据的置信区间。", "",
              "|轮次规则|臂|整体RMSE|高值RMSE|普通日RMSE|消散转折RMSE|", "|---|---|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        values = [(fmt(getattr(row, key + "_mean")) + " ± " + fmt(getattr(row, key + "_sd")))
                  if row.complete_three_seed_group else "未拟合" if row.n_evaluated == 0 else "未完整" for key in RMSES]
        lines.append(f"|{row.policy}|{row.arm}|" + "|".join(values) + "|")
    lines += ["", "高值为观测>75；普通日≤75；消散转折日为昨日观测>75、今日≤75，属于普通日的子集。", "",
              "## 主要对照与交互", "", "差值=前者−后者；误差差值为负表示该指标下降。"
              "D−C、F−E观察关联惩罚的增量；E−C、F−D观察季节条件的增量。"
              "交互(F−E)−(D−C)仅为描述性差中差，不能据此作显著性或因果归因。", "",
              "|对照（selected）|完整配对|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|Δ转折RMSE|同时满足四项seed数|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate.loc[aggregate.policy.eq("selected")].itertuples(index=False):
        values = [fmt(getattr(row, "difference_" + key + "_mean")) for key in RMSES]
        passed = "—" if row.contrast.startswith("(") else "未评估" if not row.complete_three_seed_contrast else str(row.joint_four_metric_pass_count) + "/3"
        lines.append(f"|{row.contrast}|{row.n_complete_pairs}/3|" + "|".join(values) + f"|{passed}|")
    lines += ["", "四项条件：高值RMSE下降，同时整体、普通日和消散转折RMSE均不增加。"
              "这是内部筛选的点估计判据，不能替代独立验证；也不能以高值改善抵消其他组恶化。", ""]
    joint = aggregate.loc[aggregate.policy.eq("selected") & aggregate.contrast.eq("F-A")]
    if len(joint) and bool(joint.iloc[0].complete_three_seed_contrast):
        row = joint.iloc[0]
        if int(row.joint_four_metric_pass_count) == 3:
            lines += ["F在本次内部筛选的3个配对中均满足上述四项RMSE条件；"
                      "完整筛选还必须同时检查下方三项事件条件，不能只凭这四项判断通过。", ""]
        else:
            lines += [f"F在本次内部筛选仅{int(row.joint_four_metric_pass_count)}/3个配对满足四项条件，"
                      "尚未得到跨seed稳定兼顾高值与普通日的收益，不据此替换A。", ""]
    else:
        lines += ["F未完成全部seed的配额、资格和预测对照；组合停在生成资格阶段，"
                  "不能判断其预测精度、高值峰幅或峰时改善，也不能用缺失结果证明组合无效。", ""]
    lines += ["## 全部seed结果", "", "|seed|臂|轮次规则|epoch|整体RMSE|高值RMSE|普通日RMSE|转折RMSE|误报|漏报|",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in metrics.sort_values(["policy", "seed", "arm"]).to_dict("records"):
        values = [fmt(row[key]) for key in RMSES]
        epoch = row.get("epoch", row.get("epochs", "—"))
        lines.append(f"|{row['seed']}|{row['arm']}|{row['policy']}|{epoch}|" + "|".join(values) +
                     f"|{row['false_alarm_count']}|{row['missed_high_count']}|")
    lines += ["", "## 生成结果", "", "完整逐seed原始汇总保存在generation_summary.csv；"
              "配额不完整、历史一致性失败、峰值惩罚无活性和DI/RI符号情况均保留，不能按方法名称推定约束生效。", ""]
    generation_tables = [
        ("seed", "arm", "n_requested", "n_accepted", "quota_complete", "qualified"),
        ("seed", "arm", "corr_pm_DI", "corr_pm_RI", "generated_peak", "n_high", "n_gt150"),
        ("seed", "arm", "peak_rejections", "history_rejections", "unique_source_contexts", "effective_aux_weight"),
    ]
    for columns in generation_tables:
        preferred = [name for name in columns if name in generation]
        lines += ["|" + "|".join(preferred) + "|", "|" + "|".join("---" for _ in preferred) + "|"]
        for row in generation.sort_values(["seed", "arm"]).to_dict("records"):
            values = []
            for name in preferred:
                value = row[name]
                values.append("—" if pd.isna(value) else fmt(value, 4) if name.startswith("corr_") else
                              fmt(value) if name in ("generated_peak", "effective_aux_weight") else str(value))
            lines.append("|" + "|".join(values) + "|")
        lines += [""]
    if "failure_stage_summary" in metadata:
        failure = metadata["failure_stage_summary"]
        f = failure.loc[failure.arm.eq("F")]
        total_missing = int(f.n_missing.sum())
        if (int(f.no_static_candidate.sum()) == 0 and int(f.no_AP_candidate_after_static.sum()) == 0
                and int(f.history_after_static_AP.sum()) == total_missing):
            lines += [f"F的{total_missing}个未完成槽位均存在通过基本检查（有限性、变量域、派生恒等式、峰值）与AP检查的候选，"
                      "随后因21变量的目标日－历史context差值超出训练经验范围而被拒绝。"
                      "这不是DI/RI方向硬筛选造成的；该经验范围也不是物理定律，不能从拒绝次数直接断定"
                      "门槛过严、生成过程不可能或应放宽物化约束。", ""]
        lines += ["|F的seed|未完成槽位|这些槽位涉及的不同context数|", "|---:|---:|---:|"]
        for row in f.sort_values("seed").itertuples(index=False):
            lines.append(f"|{int(row.seed)}|{int(row.n_missing)}|{int(row.unique_failed_contexts)}|")
        d = failure.loc[failure.arm.eq("D") & failure.seed.eq(42)]
        if len(d):
            row = d.iloc[0]
            lines += ["", f"D的seed42另有{int(row.n_missing)}个未完成槽位，按互斥首失败阶段分为："
                      f"基本检查（有限性、域、恒等式、峰值）后无候选{int(row.no_static_candidate)}、"
                      f"基本检查后无AP合格候选{int(row.no_AP_candidate_after_static)}、"
                      f"基本检查与AP后无历史合格候选{int(row.history_after_static_AP)}。"
                      "不能把所有臂的失败统一归因于历史门槛，也不能把基本检查失败一律归为变量域问题。", ""]
        link = ROOT / "diagnostics/seasonal_candidate_failures_20261017/拒绝原因诊断.md"
        lines += ["重复context不是独立污染事件。本轮未改变验收规则或追加候选。"
                  f"逐变量与逐槽位证据见[零拟合拒绝诊断]({link.as_posix()})；该诊断只读取训练与候选，"
                  "数值最高日期2021年2月21日。", ""]
    lines += ["", "## 峰幅与峰时", ""]
    if events is not None and len(events):
        lines += ["全部预先定义污染过程的明细保存在event_metrics.csv。"
                  "峰幅应看真实峰日的预测，峰时需保留未检出事件；不能删掉未检出后只评价命中事件。"
                  "本报告不以全期最大预测日期偏移替代逐事件一对一匹配，也不选取有利事件说明改进。", "",
                  f"事件明细共{len(events)}行，列名：" + "、".join(map(str, events.columns)) + "。", ""]
        lines += ["|轮次规则|臂|真实事件数|匹配事件数|未检出事件数|真实峰日幅度RMSE|匹配峰时绝对误差和／天|",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in summary.itertuples(index=False):
            values = [fmt(getattr(row, key + "_mean")) for key in
                      ("n_observed_events", "n_matched_events", "n_missed_events", "event_peak_amplitude_rmse",
                       "matched_peak_time_absolute_error_sum")]
            lines.append(f"|{row.policy}|{row.arm}|" + "|".join(values) + "|")
        lines += ["", "匹配事件减少时，峰时绝对误差和也可能下降，因此必须与未检出事件数一起看，"
                  "不能单独将其变小解释成峰时改善。", ""]
    else:
        lines += ["未提供完整逐事件匹配明细，因此本报告不声称峰时已经改善。"
                  "全期峰日估计和全期最大预测日期保存在逐seed结果，只是补充诊断。", ""]
    lines += ["## 冻结的七项筛选判据", "", "F相对A除四项RMSE条件外，还要求真实峰日幅度RMSE降低、"
              "未检出真实事件数不增加、匹配峰时绝对误差和不增加。3个seed均需全部满足，且配额和资格完整。", "",
              "|seed|F完整资格|七项全部满足|", "|---:|---|---|"]
    for row in gate.itertuples(index=False):
        status = "未评估" if not row.qualified else "是" if row.passed else "否"
        lines.append(f"|{row.seed}|{'是' if row.qualified else '否'}|{status}|")
    if not gate.qualified.all():
        lines += ["", f"只有{int(gate.qualified.sum())}/3个seed具备F完整生成资格；"
                  "缺失seed的七项预测门槛未得到评估。组合未满足完整通过条件，停在生成验收阶段，"
                  "不自动投入外层实验；该状态不能解释为预测精度已被证明没有改善。", ""]
    else:
        lines += ["", f"完整筛选通过{int(gate.passed.sum())}/3个seed。"
                  + ("仅作为内部候选，后续复核须预先冻结，不自动采用或启动外层实验。" if gate.passed.all()
                     else "未达到预先冻结的完整通过条件，不据此替换A或自动投入外层实验。"), ""]
    lines += ["## 范围", "", "这是共享生成器的粗季节条件试验，未把四季拆成独立预测专家。"
              "历史窗口保持真实连续，预测时不使用真实当日浓度或真实涨跌阶段路由。"
              "生成物化代理、物理域和定义一致性各自记账，不能认证合成样本为独立真实事件。", "",
              "本轮为专利路线的明确扩展：固定26列特征、强制扩充研究臂及共同非负MSE预测器，"
              "不是专利原始触发阈值、特征筛选及全流程的严格复现。"
              "当前使用当日环境及截至前日的实测PM历史作当日估计，不能解释成未来自由递推预报。"
              "使用用户指定的最终插补数据，未重新拟合上游CTGAN，也不能认证其独立性。", "",
              "报告程序新增拟合、GAN调用、优化器更新、模型加载及源数据数值读取均为0。"
              "图1固定seed42、selected、完整365天和全部散点；F未拟合时仅画已完成的A/B对照，"
              "明确不代表组合预测。图2保留全部seed及未拟合状态，图3保留全部GAN资格。", ""]
    (report / "完整结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    track(Path(__file__))
    track(ROOT / "report_epl_mlp_20261017.py")
    completion = read_json(out / "run_complete.json")
    if not completion.get("completed"):
        raise ValueError("Wait until all prespecified arms, including failures, have frozen terminal status.")
    metrics = normalise_arms(read_csv(out / "validation_metrics.csv"))
    generation = normalise_arms(read_csv(out / "generation_summary.csv"))
    fits = normalise_arms(read_csv(out / "fit_inventory.csv"))
    if not {"fit_type", "status", "actual_new_fits", "seed", "arm"}.issubset(fits):
        raise ValueError("Actual fit inventory is required, including failed attempts.")
    if (fits.actual_new_fits < 0).any():
        raise ValueError("Invalid fit count.")
    expected_inventory = {(kind, seed, arm) for kind, arms in (("GAN", "CDEF"), ("MLP", ARMS))
                          for seed in SEEDS for arm in arms}
    actual_inventory = set(fits[["fit_type", "seed", "arm"]].itertuples(index=False, name=None))
    if len(fits) != 30 or actual_inventory != expected_inventory:
        raise ValueError("Every planned GAN/MLP arm and seed needs one terminal record, including skips/failures.")
    if len(generation) != 15 or set(generation[["seed", "arm"]].itertuples(index=False, name=None)) != {
            (seed, arm) for seed in SEEDS for arm in "BCDEF"}:
        raise ValueError("Generation qualification must retain all B-F arm/seed outcomes.")
    qualifications = qualification_map(generation)
    metrics, frames, checks = recompute_predictions(out, metrics)
    if metrics.empty:
        raise ValueError("No completed prediction. Use the failure inventory rather than figures.")
    summary = summarise(metrics, qualifications)
    choices = verify_epoch_decisions(metrics)
    pairs, aggregate = contrasts(metrics, qualifications)
    stage = stages(frames)
    events = read_csv(out / "event_metrics.csv") if (out / "event_metrics.csv").is_file() else None
    event_checks = verify_event_table(events, metrics, frames)
    gate = verify_screening(read_json(out / "screening_decision.json"), metrics, qualifications)
    metadata = {name: read_json(out / (name + ".json")) for name in
                ("gan_metadata", "AP_bridge", "AP_patent_reference", "training_reference", "split",
                 "protocol_before_training") if (out / (name + ".json")).is_file()}
    failure_path = ROOT / "diagnostics/seasonal_candidate_failures_20261017/failure_stage_summary.csv"
    if failure_path.is_file():
        metadata["failure_stage_summary"] = read_csv(failure_path)
        diag_audit = read_json(failure_path.parent / "diagnostic_audit.json")
        if (not diag_audit.get("verified") or diag_audit.get("new_fits") != 0 or
                diag_audit.get("validation_data_reads") != 0 or
                pd.Timestamp(diag_audit["maximum_numeric_date"]) > pd.Timestamp("2021-02-21") or
                diag_audit["output_sha256"].get(str(failure_path.resolve())) != sha(failure_path)):
            raise ValueError("Failure-stage diagnosis must remain frozen, zero-fit, and training/candidate-only.")
        metadata["failure_diagnostic_audit"] = diag_audit
    report = out / "report"
    report.mkdir(parents=True, exist_ok=True)
    tables = {"validation_per_seed.csv": metrics, "group_mean_sd.csv": summary,
              "matched_contrasts_per_seed.csv": pairs, "matched_contrasts_mean_sd.csv": aggregate,
              "prediction_metric_recomputation.csv": checks, "actual_fit_inventory.csv": fits,
              "generation_summary.csv": generation, "paired_stage_sse_decomposition.csv": stage,
              "epoch_selection_recomputation.csv": choices, "event_metric_recomputation.csv": event_checks,
              "screening_decision_recomputation.csv": gate}
    if events is not None:
        tables["event_metrics.csv"] = events
    for name, table in tables.items():
        save(report, name, table)
    artifacts, corr_columns = figures(report, metrics, frames, summary, generation, qualifications)
    write_markdown(report, completion, metrics, summary, pairs, aggregate, generation, fits, events, qualifications, gate, metadata)
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise RuntimeError(f"Report input changed: {path}")
    receipt = {"verified": True, "actual_new_fits": 0, "models_loaded": 0, "GAN_forward_calls": 0,
               "optimizer_updates": 0, "raw_data_files_read": 0,
               "experiment_actual_fits": {str(k): int(v) for k, v in fits.groupby("fit_type").actual_new_fits.sum().items()},
               "prediction_files_checked": len(frames), "summary_rows": len(summary),
               "maximum_prediction_metric_error": float(checks.maximum_metric_error.max()),
               "complete_group_means_only": True, "primary_policy": "selected", "fixed_plot_seed": 42,
               "fixed_plot_arm_pair": ["A", "F" if (42, "F", "selected") in frames and
                                       qualifications.get((42, "F"), False) else "B"],
               "inner_screening_dates": ["2021-03-01", "2022-02-28"],
               "distinct_MLP_trajectories_rechecked": int(choices[["seed", "arm"]].drop_duplicates().shape[0]),
               "distinct_selected_argmins_rechecked": int(choices.policy.eq("selected").sum()),
               "fixed200_checkpoint_states_checked": int(choices.policy.eq("fixed200").sum()),
               "checkpoint_policy_rows_checked": len(choices),
               "full_seven_part_screening_pass_count": int(gate.passed.sum()),
               "same_inner_dates_for_epoch_selection_and_candidate_screening": True,
               "independent_test_claim": False, "event_metric_rows": 0 if events is None else len(events),
               "correlation_columns_used": corr_columns, "input_sha256": HASHES, "figure_paths": artifacts,
               "output_sha256": {str(p): sha(p) for p in report.rglob("*") if p.is_file() and
                                 p.name != "report_integrity_audit.json"}}
    dump(report / "report_integrity_audit.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("verified", "actual_new_fits", "experiment_actual_fits",
                                                   "prediction_files_checked", "summary_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
