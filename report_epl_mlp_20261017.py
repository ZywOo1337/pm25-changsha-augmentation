"""Zero-fit report of the frozen 26-feature MLP MSE/EPL loss comparison."""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT/"outputs/epl_mlp_20261017"
BACKGROUND = ROOT/"outputs/affine_composition_20261016/report/all45_groups_mean_sd.csv"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
LOSSES = ("MSE", "EPL")
FLABEL = {"main": "主期", "historical_2020": "2020期", "historical_2021": "2021期"}
COLOR = {"MSE": "#0072B2", "EPL": "#D55E00"}
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() in (".xlsx", ".joblib", ".pt", ".npz") or path.name == "supplied_data.csv":
        raise ValueError("This report only reads saved CSV/JSON outcomes, not models or raw data.")
    digest = sha(path)
    if str(path) in HASHES and HASHES[str(path)] != digest:
        raise RuntimeError(f"Input changed while reporting: {path}")
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def js(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def save(report, name, frame):
    frame.to_csv(report/name, index=False, encoding="utf-8-sig")


def dump(path, record):
    Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fmt(value, decimals=2):
    return "—" if pd.isna(value) else f"{float(value):.{decimals}f}"


def cjk(size=7.5):
    findfont(FontProperties(family="SimSun"), fallback_to_default=False)
    return FontProperties(family=["SimSun", "Times New Roman"], size=size)


def style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"], "font.size": 7.5,
        "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "axes.linewidth": .65, "lines.linewidth": 1., "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "svg.fonttype": "path", "text.parse_math": False,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True})


def axes_style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(pad=3)


def save_figure(fig, folder, name):
    paths = []
    for suffix in ("png", "svg"):
        path = folder/f"{name}.{suffix}"
        fig.savefig(path, dpi=600, facecolor="white")
        paths.append(str(path))
    plt.close(fig)
    return paths


def recompute_predictions(out, metrics):
    frames, checks = {}, []
    for row in metrics.itertuples(index=False):
        frame = csv(out/f"fold_{row.fold}"/f"seed_{int(row.seed)}"/row.loss/"predictions.csv")
        frame["date"] = pd.to_datetime(frame.date)
        if (not frame.date.is_monotonic_increasing or frame.date.duplicated().any() or
                frame.date.max() > pd.Timestamp("2023-08-31")):
            raise ValueError("Unexpected date outside the saved known validation period.")
        y, pred, lag = (frame[key].to_numpy(float) for key in
                        ("observed_pm25", "predicted_pm25", "observed_lag1"))
        if not np.isfinite(np.column_stack([y, pred, lag])).all():
            raise ValueError("Nonfinite saved prediction cannot be silently removed.")
        error, high, delta = pred-y, y > 75, y-lag
        computed = dict(n=len(y), rmse_all=float(np.sqrt(np.mean(error**2))),
                        mae=float(abs(error).mean()), r2=float(1.-np.sum(error**2)/np.sum((y-y.mean())**2)),
                        false_alarm_count=int(((pred > 75)&~high).sum()),
                        missed_high_count=int(((pred <= 75)&high).sum()),
                        n_negative_prediction=int((pred < 0).sum()))
        for name, mask in (("high", high), ("clean", ~high), ("gt115", y > 115),
                           ("gt150", y > 150), ("high_rise", high&(delta > 0)),
                           ("high_fall", high&(delta < 0))):
            errors = error[mask]
            computed["n_"+name] = int(mask.sum())
            computed["rmse_"+name] = float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan
            computed["mae_"+name] = float(abs(errors).mean()) if len(errors) else np.nan
            computed["bias_"+name] = float(errors.mean()) if len(errors) else np.nan
        peak, maximum = int(y.argmax()), int(pred.argmax())
        computed.update(below_fraction_high=float((error[high] < 0).mean()),
                        peak_observed=float(y[peak]), peak_prediction=float(pred[peak]),
                        maximum_prediction=float(pred[maximum]),
                        global_peak_date_offset_days=int((frame.date.iloc[maximum]-frame.date.iloc[peak]).days))
        discrepancies = []
        for key, value in computed.items():
            original = float(getattr(row, key))
            if pd.isna(value):
                if not pd.isna(original):
                    raise ValueError(f"Unexpected defined empty-group metric: {key}")
            else:
                discrepancies.append(abs(original-value))
        difference = float(max(discrepancies, default=0.))
        if (difference > 1e-9 or pd.Timestamp(row.peak_date) != frame.date.iloc[peak] or
                pd.Timestamp(row.maximum_prediction_date) != frame.date.iloc[maximum]):
            raise ValueError(f"Saved metrics disagree: {row.fold}/{row.seed}/{row.loss}")
        frames[row.fold, int(row.seed), row.loss] = frame
        checks.append(dict(fold=row.fold, seed=int(row.seed), loss=row.loss,
                           n=len(frame), maximum_metric_error=difference,
                           n_negative_prediction=computed["n_negative_prediction"],
                           final_date=str(frame.date.max().date()), verified=True))
    for fold in FOLDS:
        available = [frame for (name, _, _), frame in frames.items() if name == fold]
        if available:
            reference = available[0]
            for frame in available[1:]:
                pd.testing.assert_series_equal(frame.date, reference.date, check_names=False)
                np.testing.assert_array_equal(frame.observed_pm25, reference.observed_pm25)
                np.testing.assert_array_equal(frame.observed_lag1, reference.observed_lag1)
    return frames, pd.DataFrame(checks)


def tabulate(metrics, fits):
    numeric = [name for name in metrics if pd.api.types.is_numeric_dtype(metrics[name])
               and name not in ("seed", "epochs", "gamma_raw", "gamma_normalized")]
    rows, individual, paired_summary = [], [], []
    indexed = metrics.set_index(["fold", "seed", "loss"])
    for fold in FOLDS:
        for kind in LOSSES:
            group = metrics.loc[metrics.fold.eq(fold)&metrics.loss.eq(kind)]
            fitting = fits.loc[fits.fold.eq(fold)&fits.loss.eq(kind)]
            row = dict(fold=fold, loss=kind, n_expected=3, n_available=len(group),
                       failed_networks=int(fitting.status.ne("completed").sum()),
                       available_seeds=",".join(map(str, sorted(group.seed.astype(int)))),
                       missing_seeds=",".join(map(str, sorted(set(SEEDS)-set(group.seed.astype(int))))))
            for metric in numeric:
                row[metric+"_mean"] = float(group[metric].mean()) if len(group) else np.nan
                row[metric+"_sd"] = float(group[metric].std(ddof=1)) if len(group) > 1 else np.nan
            rows.append(row)
        for seed in SEEDS:
            present = {kind: (fold, seed, kind) in indexed.index for kind in LOSSES}
            row = dict(fold=fold, seed=seed, comparison="EPL-MSE",
                       MSE_available=present["MSE"], EPL_available=present["EPL"],
                       complete_pair=all(present.values()))
            for metric in numeric:
                a = float(indexed.loc[(fold, seed, "EPL"), metric]) if present["EPL"] else np.nan
                b = float(indexed.loc[(fold, seed, "MSE"), metric]) if present["MSE"] else np.nan
                row["EPL_"+metric], row["MSE_"+metric] = a, b
                row["difference_"+metric] = a-b if row["complete_pair"] else np.nan
                if metric.startswith("rmse_") or metric == "mae":
                    row["percent_"+metric] = 100.*(a-b)/b if row["complete_pair"] and b != 0 else np.nan
            individual.append(row)
    individual = pd.DataFrame(individual)
    changes = [key for key in individual if key.startswith(("difference_", "percent_"))]
    for fold in FOLDS:
        group = individual.loc[individual.fold.eq(fold)&individual.complete_pair]
        row = dict(fold=fold, comparison="EPL-MSE", n_expected=3, n_complete_pairs=len(group),
                   missing_pair_seeds=",".join(map(str, individual.loc[individual.fold.eq(fold)&~individual.complete_pair, "seed"])),
                   high_improved_without_all_or_clean_increase_seed_count=int(((group.difference_rmse_high < -1e-10)&
                       (group.difference_rmse_all <= 1e-10)&(group.difference_rmse_clean <= 1e-10)).sum()))
        for key in changes:
            row[key+"_mean"] = float(group[key].mean()) if len(group) else np.nan
            row[key+"_sd"] = float(group[key].std(ddof=1)) if len(group) > 1 else np.nan
        paired_summary.append(row)
    return pd.DataFrame(rows), individual, pd.DataFrame(paired_summary)


def training_curves(out, fits):
    frames, rows = {}, []
    for row in fits.itertuples(index=False):
        path = out/f"fold_{row.fold}"/f"seed_{int(row.seed)}"/row.loss/"training_history.csv"
        if path.stat().st_size <= 2:
            history = pd.DataFrame(columns=("epoch", "train_RMSE_raw", "endpoint_objective"))
            track(path)
        else:
            history = csv(path)
        if len(history):
            if (not history.epoch.is_monotonic_increasing or history.epoch.duplicated().any() or
                    not np.isfinite(history[["train_RMSE_raw", "endpoint_objective"]].to_numpy(float)).all()):
                raise ValueError("Invalid saved training curve.")
            if row.status == "completed" and (len(history) != 200 or history.epoch.iloc[-1] != 200):
                raise ValueError("Completed fit lacks its fixed 200 epochs.")
        frames[row.fold, int(row.seed), row.loss] = history
        summary = dict(fold=row.fold, seed=int(row.seed), loss=row.loss, status=row.status,
                       epochs_completed=int(row.epochs_completed),
                       train_RMSE_epoch150=np.nan, train_RMSE_epoch200=np.nan,
                       train_RMSE_change_150_to_200=np.nan,
                       objective_epoch150=np.nan, objective_epoch200=np.nan,
                       objective_change_150_to_200=np.nan)
        if len(history):
            by_epoch = history.set_index("epoch")
            if 150 in by_epoch.index:
                summary["train_RMSE_epoch150"] = float(by_epoch.loc[150, "train_RMSE_raw"])
                summary["objective_epoch150"] = float(by_epoch.loc[150, "endpoint_objective"])
            if 200 in by_epoch.index:
                summary["train_RMSE_epoch200"] = float(by_epoch.loc[200, "train_RMSE_raw"])
                summary["objective_epoch200"] = float(by_epoch.loc[200, "endpoint_objective"])
            summary["train_RMSE_change_150_to_200"] = summary["train_RMSE_epoch200"]-summary["train_RMSE_epoch150"]
            summary["objective_change_150_to_200"] = summary["objective_epoch200"]-summary["objective_epoch150"]
        rows.append(summary)
    return frames, pd.DataFrame(rows)


def verify_stage_diagnostics(out, frames, report):
    source = out/"paired_stage_SSE_decomposition.csv"
    if not source.is_file():
        return None
    table = csv(source)
    peaks = csv(out/"paired_peak_and_stage_diagnostics.csv")
    audit = js(out/"stage_diagnosis_audit.json")
    if not audit.get("verified") or len(table) != 36 or len(peaks) != 9:
        raise ValueError("The fixed-model phase diagnosis is incomplete.")
    for fold in FOLDS:
        for seed in SEEDS:
            mse, epl = frames[fold, seed, "MSE"], frames[fold, seed, "EPL"]
            y, lag = mse.observed_pm25.to_numpy(float), mse.observed_lag1.to_numpy(float)
            a, b = mse.predicted_pm25.to_numpy(float)-y, epl.predicted_pm25.to_numpy(float)-y
            high, delta = y > 75, y-lag
            groups = {"clean": ~high, "high_rise": high&(delta > 0),
                      "high_fall": high&(delta < 0), "high_equal": high&(delta == 0)}
            if not np.stack(list(groups.values())).sum(axis=0).astype(int).tolist() == [1]*len(y):
                raise ValueError("Phase groups must be mutually exclusive and exhaustive.")
            total = float(np.mean(b*b)-np.mean(a*a))
            contribution_sum = 0.
            for name, mask in groups.items():
                saved = table.loc[table.fold.eq(fold)&table.seed.eq(seed)&table.group.eq(name)]
                if len(saved) != 1:
                    raise ValueError("Each fixed model pair must retain all four groups.")
                saved = saved.iloc[0]
                change = float(np.sum(b[mask]**2)-np.sum(a[mask]**2))
                np.testing.assert_allclose([saved.n, saved.EPL_minus_MSE_SSE,
                                            saved.contribution_to_overall_MSE_change,
                                            saved.total_overall_MSE_change],
                                           [int(mask.sum()), change, change/len(y), total], atol=1e-9, rtol=1e-12)
                contribution_sum += change/len(y)
            np.testing.assert_allclose(contribution_sum, total, atol=1e-10, rtol=1e-12)
    save(report, "paired_stage_SSE_decomposition.csv", table)
    save(report, "paired_peak_and_stage_diagnostics.csv", peaks)
    phase_summary = table.groupby(["fold", "group"], sort=False).agg(
        n=("n", "first"), contribution_mean=("contribution_to_overall_MSE_change", "mean"),
        contribution_sd=("contribution_to_overall_MSE_change", "std"),
        total_overall_MSE_change_mean=("total_overall_MSE_change", "mean")).reset_index()
    save(report, "phase_SSE_mean_contributions.csv", phase_summary)
    return phase_summary


def figures(report, frames, summary, metrics, histories):
    style()
    folder = report/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    mm, paths = 1/25.4, []
    fig, axes = plt.subplots(1, 3, figsize=(172*mm, 65*mm))
    fig.subplots_adjust(left=.07, right=.985, bottom=.19, top=.80, wspace=.34)
    for index, (ax, metric, title) in enumerate(zip(axes,
            ("rmse_high", "rmse_all", "rmse_clean"), ("高值", "整体", "普通日"))):
        for kind, offset, marker in (("MSE", -.065, "o"), ("EPL", .065, "s")):
            ys, sds = [], []
            for fold in FOLDS:
                row = summary.loc[summary.fold.eq(fold)&summary.loss.eq(kind)].iloc[0]
                ys.append(row[metric+"_mean"])
                sds.append(0. if pd.isna(row[metric+"_sd"]) else row[metric+"_sd"])
            x = np.arange(3)+offset
            ax.errorbar(x, ys, yerr=sds, marker=marker, ms=3.8, color=COLOR[kind],
                        ls="--" if kind == "EPL" else "-", lw=.85, elinewidth=.7, capsize=2, label=kind)
            for j, y in enumerate(ys):
                if pd.isna(y):
                    ax.text(j+offset, .05, "未完成", transform=ax.get_xaxis_transform(),
                            ha="center", fontproperties=cjk(6), rotation=90, color=COLOR[kind])
        ax.set_xticks(range(3), [FLABEL[x] for x in FOLDS], fontproperties=cjk())
        ax.set_xlim(-.35, 2.35)
        ax.set_title(f"({chr(97+index)}) {title}", loc="left", fontproperties=cjk(8))
        ax.set_ylabel("RMSE / (μg·m⁻³)")
        axes_style(ax)
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], labels=LOSSES,
               loc="upper center", bbox_to_anchor=(.53, .99), ncol=2, handlelength=2.5)
    paths += save_figure(fig, folder, "Fig01_三期MSE与EPL误差")

    # Fixed seed42, common square axes.  Negative values are preserved and
    # expand the common limits if present rather than being hidden below zero.
    fixed = {kind: frames.get(("main", 42, kind)) for kind in LOSSES}
    available = [frame for frame in fixed.values() if frame is not None]
    low = min(0., min(float(frame[["observed_pm25", "predicted_pm25"]].min().min()) for frame in available)) if available else 0.
    high = max(250., max(float(frame[["observed_pm25", "predicted_pm25"]].max().max()) for frame in available)) if available else 250.
    lower, upper = np.floor(low/50.)*50., np.ceil(high/50.)*50.
    fig, axes = plt.subplots(1, 2, figsize=(172*mm, 92*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.985, bottom=.26, top=.88, wspace=.22)
    for index, (ax, kind) in enumerate(zip(axes, LOSSES)):
        ax.plot([lower, upper], [lower, upper], color="black", ls=(0, (4, 3)), lw=.85)
        frame = fixed[kind]
        if frame is None:
            ax.text(.5, .5, "未完成", transform=ax.transAxes, ha="center", fontproperties=cjk())
        else:
            mask = frame.observed_pm25 > 75
            ax.scatter(frame.loc[~mask, "observed_pm25"], frame.loc[~mask, "predicted_pm25"],
                       s=8, color="#AAAAAA", edgecolors="none", alpha=.65)
            ax.scatter(frame.loc[mask, "observed_pm25"], frame.loc[mask, "predicted_pm25"],
                       s=20, facecolors="none", edgecolors="black", linewidths=.75)
            row = metrics.loc[metrics.fold.eq("main")&metrics.seed.eq(42)&metrics.loss.eq(kind)].iloc[0]
            ax.text(.045, .96, "R² = "+fmt(row.r2, 3)+"\nRMSE = "+fmt(row.rmse_all)+
                    "\n高值 RMSE = "+fmt(row.rmse_high), transform=ax.transAxes,
                    va="top", fontproperties=cjk(7), linespacing=1.3)
        ax.set_title(f"({chr(97+index)}) {kind}", loc="left", pad=6)
        ax.set_xlim(lower, upper)
        ax.set_ylim(lower, upper)
        ax.set_aspect("equal", adjustable="box")
        step = 50. if upper-lower <= 400 else 100.
        ax.set_xticks(np.arange(lower, upper+.1, step))
        ax.set_yticks(np.arange(lower, upper+.1, step))
        ax.set_xlabel("观测浓度 / (μg·m⁻³)", fontproperties=cjk(8))
        if index == 0:
            ax.set_ylabel("估计浓度 / (μg·m⁻³)", fontproperties=cjk(8))
        axes_style(ax)
    handles = [Line2D([], [], marker="o", ls="none", color="#AAAAAA", ms=3.5, label="观测值 ≤75"),
               Line2D([], [], marker="o", ls="none", mfc="none", mec="black", ms=4, label="观测值 >75"),
               Line2D([], [], color="black", ls=(0, (4, 3)), lw=.85, label="1∶1线")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .01), ncol=3,
               prop=cjk(7), handlelength=2, columnspacing=2)
    paths += save_figure(fig, folder, "Fig02_主期seed42两损失散点")

    # January 5--15 is kept even when a model's own maximum is elsewhere.
    fig, ax = plt.subplots(figsize=(168*mm, 79*mm))
    fig.subplots_adjust(left=.10, right=.98, bottom=.20, top=.83)
    plotted = []
    if available:
        reference = available[0]
        interval = reference.loc[reference.date.between("2023-01-05", "2023-01-15")]
        if len(interval) != 11:
            raise ValueError("The predefined process interval requires exactly 11 dates.")
        ax.plot(interval.date, interval.observed_pm25, color="black", marker="o", ms=3, lw=1.2, label="观测")
        for kind, marker, ls in (("MSE", "s", "-"), ("EPL", "^", "--")):
            frame = fixed[kind]
            if frame is None:
                ax.plot([], [], color=COLOR[kind], ls=ls, label=kind+"（未完成）")
                continue
            subset = frame.loc[frame.date.between("2023-01-05", "2023-01-15")]
            ax.plot(subset.date, subset.predicted_pm25, color=COLOR[kind], ls=ls, marker=marker,
                    ms=3, lw=1., label=kind)
            plotted.extend(dict(date=str(row.date.date()), seed=42, loss=kind,
                                observed_pm25=float(row.observed_pm25), predicted_pm25=float(row.predicted_pm25))
                           for row in subset.itertuples(index=False))
        values = [row["predicted_pm25"] for row in plotted]+interval.observed_pm25.tolist()
        bottom, top = min(0., np.floor(min(values)/50.)*50.), max(250., np.ceil(max(values)/50.)*50.)
        ax.set_ylim(bottom, top)
    else:
        ax.text(.5, .5, "固定seed42无完成预测", transform=ax.transAxes, ha="center", fontproperties=cjk())
    ax.set_xlim(pd.Timestamp("2023-01-04 18:00"), pd.Timestamp("2023-01-15 06:00"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_ylabel("PM₂.₅ / (μg·m⁻³)")
    ax.set_xlabel("日期（2023年）", fontproperties=cjk(8))
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.03), ncol=3, prop=cjk(7))
    axes_style(ax)
    paths += save_figure(fig, folder, "Fig03_主期seed42固定Jan05至15过程")
    save(report, "Fig03_固定窗口绘图数据.csv", pd.DataFrame(plotted))

    fig, axes = plt.subplots(1, 3, figsize=(172*mm, 69*mm))
    fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.81, wspace=.30)
    all_curve_values = [history.train_RMSE_raw.to_numpy(float) for history in histories.values() if len(history)]
    curve_top = np.ceil(max(float(values.max()) for values in all_curve_values)/5.)*5. if all_curve_values else 45.
    for index, (ax, fold) in enumerate(zip(axes, FOLDS)):
        for kind in LOSSES:
            pieces = []
            for seed in SEEDS:
                history = histories.get((fold, seed, kind))
                if history is not None and len(history):
                    ax.plot(history.epoch, history.train_RMSE_raw, color=COLOR[kind], alpha=.18, lw=.5)
                    pieces.append(history[["epoch", "train_RMSE_raw"]])
            if pieces:
                pooled = pd.concat(pieces).groupby("epoch").train_RMSE_raw.mean()
                ax.plot(pooled.index, pooled.values, color=COLOR[kind],
                        lw=1., ls="--" if kind == "EPL" else "-", label=kind)
        ax.set_xlim(1, 200)
        ax.set_ylim(0, curve_top)
        ax.set_title(f"({chr(97+index)}) {FLABEL[fold]}", loc="left", fontproperties=cjk(8))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("训练 RMSE / (μg·m⁻³)", fontproperties=cjk(8))
        axes_style(ax)
    handles = [Line2D([], [], color=COLOR[kind], ls="--" if kind == "EPL" else "-", label=kind) for kind in LOSSES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .99), ncol=2)
    paths += save_figure(fig, folder, "Fig04_固定200epoch训练RMSE")

    fig, ax = plt.subplots(figsize=(99*mm, 76*mm))
    fig.subplots_adjust(left=.19, right=.97, bottom=.20, top=.82)
    main = metrics.loc[metrics.fold.eq("main")]
    truth = float(main.peak_observed.iloc[0]) if len(main) else 231.2
    ax.axhline(truth, color="black", lw=.85, ls=(0, (4, 3)), label="观测 "+fmt(truth, 1))
    for index, seed in enumerate(SEEDS):
        pair = main.loc[main.seed.eq(seed)].set_index("loss")
        if all(kind in pair.index for kind in LOSSES):
            ax.plot([index-.09, index+.09], [pair.loc["MSE", "peak_prediction"], pair.loc["EPL", "peak_prediction"]],
                    color="#999999", lw=.7, zorder=1)
        for kind, offset, marker in (("MSE", -.09, "o"), ("EPL", .09, "s")):
            if kind in pair.index:
                ax.scatter(index+offset, pair.loc[kind, "peak_prediction"],
                           marker=marker, color=COLOR[kind], s=22, zorder=3,
                           label=kind if index == 0 else None)
    ax.set_xticks(range(3), [str(seed) for seed in SEEDS])
    ax.set_xlim(-.4, 2.4)
    ax.set_ylim(0, max(250., np.ceil(float(main.peak_prediction.max())/50.)*50.) if len(main) else 250.)
    ax.set_xlabel("Seed")
    ax.set_ylabel("峰日估计浓度 / (μg·m⁻³)", fontproperties=cjk(8))
    ax.set_title("实际峰日：2023-01-10", loc="left", fontproperties=cjk(8))
    ax.legend(loc="lower center", bbox_to_anchor=(.48, 1.08), ncol=3, prop=cjk(6.5),
              handlelength=1.6, columnspacing=1.)
    axes_style(ax)
    paths += save_figure(fig, folder, "Fig05_主期三seed实际峰日配对估计")
    return paths


def markdown(report, complete, summary, individual, paired, fits, references, convergence, background, metrics, phases):
    lines = ["# 固定小网络的MSE与EPL损失对照", "",
             "本轮为训练min–max尺度上的EPL损失适配实验：26列输入（同期环境20列＋截至前日的PM历史6列），"
             "MLP 26→64→32→1、ReLU、CPU float64、Adam学习率0.001，batch256，固定200epochs。"
             "每个时期和seed的MSE/EPL使用相同初始参数和逐epoch排列，采用最终epoch200，无提前停止或最佳checkpoint选择。"
             "输出为无界线性标量，不带非负物理映射；出现的负浓度预测全部保留，当前模型未采用。", "",
             f"实际启动{complete['new_network_fits']}次网络拟合，成功{complete['successful_networks']}次、失败{complete['failed_networks']}次。"
             "0次GAN拟合、0条生成样本；无EWT分解、无新增物化约束，也不含阶段分类或多模型混合。"
             "这是独立损失对照，不能称为严格复现原论文完整方法或专利创新已经成立。", "",
             "[原论文](https://www.ijcai.org/proceedings/2024/0568.pdf)的三支损失保留：普通平方、极端低估指数、极端高估较缓指数。"
             "目标与γ共用各自训练前缀的固定min–max尺度；λ=2为本轮标量任务约定。"
             "原始浓度从0开始10宽bin，在主众数右侧寻找首次下降cross，是明确的工程适配，未逐行复制notebook。"
             "极端误差0处保留尖点和右导数0.5；没有平滑、指数clip、梯度clip或输出clip。", "",
             "## 固定训练参考", "", "|时期|训练端点数|γ（μg·m⁻³）|目标最小值|目标跨度|EPL训练极端行数|",
             "|---|---:|---:|---:|---:|---:|"]
    for fold in FOLDS:
        row = references[fold]
        ref = row["reference"]
        lines.append(f"|{FLABEL[fold]}|{row['n_real']}|{fmt(ref['gamma_raw'])}|{fmt(ref['y_min'])}|{fmt(ref['y_span'])}|{ref['n_extreme']}|")
    lines += ["", "γ是训练损失的分支阈值；以下评价高值统一定义为观测PM₂.₅>75，普通日为≤75，二者不可混称。", "",
              "## 评价结果", "",
              "均值±样本SD来自同一时期3个seed分别计算的指标。SD不表示独立测试数据的不确定性或显著性。"
              "缺失/失败组保留分母；负预测保持原值，不截为0。误差单位μg·m⁻³。", "",
              "|时期|损失|完成seed数|整体RMSE|高值RMSE|普通日RMSE|高值偏差|负预测数（均值）|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        values = []
        for metric in ("rmse_all", "rmse_high", "rmse_clean", "bias_high"):
            mean, sd = getattr(row, metric+"_mean"), getattr(row, metric+"_sd")
            values.append("未完成" if row.n_available == 0 else fmt(mean)+(f" ± {fmt(sd)}" if pd.notna(sd) else ""))
        lines.append(f"|{FLABEL[row.fold]}|{row.loss}|{row.n_available}/3|"+"|".join(values)+
                     f"|{fmt(row.n_negative_prediction_mean, 1)}|")
    lines += ["", "## EPL−MSE配对差值", "",
              "差值<0表示RMSE下降；只按同一时期、同一seed配对。不能用高值收益单独认定总体有效。", "",
              "|时期|完整配对|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|高值改善且整体/普通日未上升的seed数|",
              "|---|---:|---:|---:|---:|---:|"]
    for row in paired.itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{row.n_complete_pairs}/3|{fmt(row.difference_rmse_all_mean)}|"
                     f"{fmt(row.difference_rmse_high_mean)}|{fmt(row.difference_rmse_clean_mean)}|"
                     f"{row.high_improved_without_all_or_clean_increase_seed_count}/{row.n_complete_pairs}|")
    if len(paired) == 3 and paired.n_complete_pairs.eq(3).all():
        guarded_periods = int(((paired.difference_rmse_high_mean < -1e-10)&
                               (paired.difference_rmse_all_mean <= 1e-10)&
                               (paired.difference_rmse_clean_mean <= 1e-10)).sum())
        lines += ["", f"按各期配对均值计算，{guarded_periods}/3期同时达到高值改善且整体/普通日RMSE不升。"
                  "高值下降不能替代对普通日代价的检验；各seed结果见下表，不能用单个散点例图代表完整结果。", ""]
    lines += ["", "|时期|seed|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|Δ误报数|Δ漏报数|Δ负预测数|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in individual.itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{row.seed}|{fmt(row.difference_rmse_all)}|{fmt(row.difference_rmse_high)}|"
                     f"{fmt(row.difference_rmse_clean)}|{fmt(row.difference_false_alarm_count, 0)}|"
                     f"{fmt(row.difference_missed_high_count, 0)}|{fmt(row.difference_n_negative_prediction, 0)}|")
    if len(individual) == 9 and individual.complete_pair.all():
        clean_worse = int((individual.difference_rmse_clean > 0).sum())
        strict_pass = int(((individual.difference_rmse_high < 0)&(individual.difference_rmse_all <= 0)&
                           (individual.difference_rmse_clean <= 0)).sum())
        lines += ["", f"**全部{clean_worse}/9组的普通日RMSE上升；严格配对条件仅{strict_pass}/9组通过。** "
                  "因此本轮不能把EPL认作满足既定精度约束的改进。", ""]
    lines += ["", "上述结论仅适用于这一个网络、固定优化器和200epoch预算。"
              "即使EPL相对该网络的MSE改善，也不能直接称为超过既有强模型；若网络本身较弱，更需保留这个边界。", "",
              "## 误报、负值与峰幅峰时", "",
              "主峰估计指在实际最高观测那一天的预测；全期最高预测可能属于另一日。"
              "日期偏移=全期最高预测日期−实际主峰日期，负值表示提前。负预测未投影为0。", "",
              "|时期|seed|损失|误报数|漏报数|负预测数|实际峰值|主峰当日估计|全期最高预测日期|日期偏移/天|",
              "|---|---:|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in metrics.itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{row.seed}|{row.loss}|{row.false_alarm_count}|{row.missed_high_count}|"
                     f"{row.n_negative_prediction}|{fmt(row.peak_observed)}|{fmt(row.peak_prediction)}|"
                     f"{row.maximum_prediction_date}|{row.global_peak_date_offset_days}|")
    lines += ["", "当前输出链接没有物理域约束，负浓度是实际局限。本轮不能据EPL损失的非对称性宣称引入了物化机理。", "",
              "## 高值上涨与回落", "",
              "按观测浓度相对前日的实际变化分组，上涨为Δ>0、回落为Δ<0；这些事后评价分组没有输入训练分支。", "",
              "|时期|损失|高值上涨RMSE|高值回落RMSE|", "|---|---|---:|---:|"]
    for row in summary.itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{row.loss}|{fmt(row.rmse_high_rise_mean)}|{fmt(row.rmse_high_fall_mean)}|")
    main_summary = summary.loc[summary.fold.eq("main")].set_index("loss")
    if len(main_summary) == 2 and main_summary.n_available.eq(3).all():
        lines += ["", f"主期高值上涨RMSE为MSE {fmt(main_summary.loc['MSE', 'rmse_high_rise_mean'])}→"
                  f"EPL {fmt(main_summary.loc['EPL', 'rmse_high_rise_mean'])}；回落则为"
                  f"{fmt(main_summary.loc['MSE', 'rmse_high_fall_mean'])}→"
                  f"{fmt(main_summary.loc['EPL', 'rmse_high_fall_mean'])}。"
                  "回落阶段的误差下降更明显，不能写成已解决上涨幅度或骤升峰。", ""]
        peak_table = metrics.loc[metrics.fold.eq("main")].pivot(index="seed", columns="loss", values="peak_prediction")
        improved_seeds = [int(seed) for seed in peak_table.index
                          if abs(peak_table.loc[seed, "EPL"]-231.2) < abs(peak_table.loc[seed, "MSE"]-231.2)]
        lines += [f"主峰观测231.2；三seed中峰日幅度误差下降的seed为{','.join(map(str, improved_seeds)) or '无'}。"
                  "不能把被单个seed拉动的平均峰幅变化当作稳定改善；全期最高预测日期与主峰日期逐模型列示，不平均日期作为效果。", ""]
    if phases is not None:
        lines += ["互斥阶段的误差平方分解满足Δ整体MSE=Σ(阶段ΔSSE/N)。"
                  "下表为三个seed的平均贡献，单位为浓度单位的平方；它是固定预测结果的描述性恒等分解，"
                  "不是各阶段机制的因果证明，也不同于平均RMSE差值。", "",
                  "|时期|普通日贡献|高值上涨贡献|高值回落贡献|高值持平贡献|整体MSE变化|",
                  "|---|---:|---:|---:|---:|---:|"]
        for fold in FOLDS:
            subset = phases.loc[phases.fold.eq(fold)].set_index("group")
            values = [float(subset.loc[name, "contribution_mean"]) for name in
                      ("clean", "high_rise", "high_fall", "high_equal")]
            lines.append(f"|{FLABEL[fold]}|"+"|".join(map(fmt, values))+
                         f"|{fmt(float(subset.total_overall_MSE_change_mean.iloc[0]))}|")
        lines += ["", "全部36个阶段行和9组峰值/阶段核对均保留在相邻CSV，空组也保留；该诊断没有反馈重训或新阈值选择。", ""]
    lines += [
              "## 拟合状态与训练预算", "", "|时期|seed|损失|状态|完成epoch数|失败原因|",
              "|---|---:|---|---|---:|---|"]
    for row in fits.itertuples(index=False):
        failure = "—" if pd.isna(row.failure) else str(row.failure).replace("|", "/")
        lines.append(f"|{FLABEL[row.fold]}|{row.seed}|{row.loss}|{row.status}|{row.epochs_completed}|{failure}|")
    lines += ["", "图4显示全部保存的200epoch训练RMSE，细线为各seed、粗线为同epoch可用seed均值。"
              "固定相同epoch预算不等于证明两种目标都已收敛；EPL也不以最小训练MSE为其唯一目标。"
              "不能仅凭不同目标的loss绝对值判断收敛优劣。epoch150→200的训练RMSE及各自目标变化见training_last50_changes.csv。"
              "本轮未根据曲线延长训练、选择epoch或读取中间验证成绩。", ""]
    if background is not None:
        old_labels = {"real_only": "真实数据", "bootstrap": "重采样", "parent_epoch100": "既有约束GAN"}
        lines += ["## 已有38列流程背景（非匹配对照）", "",
                  "以下为先前保存的38列delta_q75流程，输入、回归器和组合方式均不同，只提供项目性能背景。"
                  "不能据此归因EPL，也不能以较弱26列网络上的局部增益宣称超越该流程。", "",
                  "|时期|旧数据臂|整体RMSE|高值RMSE|普通日RMSE|", "|---|---|---:|---:|---:|"]
        for row in background.itertuples(index=False):
            lines.append(f"|{FLABEL[row.fold]}|{old_labels.get(row.arm, row.arm)}|{fmt(row.rmse_all_mean)}|"
                         f"{fmt(row.rmse_high_mean)}|{fmt(row.rmse_clean_mean)}|")
        lines += ["", "旧真实数据臂3个展示seed位置仅对应1次实际拟合。", ""]
    lines += ["## 图与实验边界", "",
              "图1为三期高值/整体/普通日RMSE及seed间SD；图2固定主期seed42，普通灰点、高值空心点、共用1∶1轴；"
              "图3固定主期seed42和2023年1月5—15日，不按本轮峰值重选窗口；图4仅为训练过程，未用于选择最终模型。", "",
              "图5同时展示主期三个seed在实际峰日的两损失估计及231.2观测线，避免固定seed42恰好较有利而造成误读。", "",
              "主证据是三期均值±SD与全部9组配对；固定seed42散点和过程图仅为预先规定的展示示例。"
              "训练RMSE是共同诊断尺度，不是EPL自身目标的收敛证明，也不能比较MSE/EPL目标数值大小。", "",
              "三个时期同城且训练前缀嵌套、验证日期重叠，不是独立地区重复。已反复查看的验证期属于探索性检验，"
              "本轮没有读取2023年9月后的新数值。当前任务是使用当日环境与截至前日实测历史的当日估计，"
              "滚动历史不同于多天自由递推预测。最终插补数据按用户指定使用，不能由本轮认证上游CTGAN全过程独立。"
              "没有自动采用模型或宣布创新成立。", ""]
    (report/"完整结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    complete, protocol = js(out/"run_complete.json"), js(out/"protocol_before_training.json")
    if not complete.get("completed") or complete.get("maximum_numeric_date") != "2023-08-31":
        raise ValueError("Wait for the completed frozen run.")
    metrics, fits = csv(out/"validation_metrics.csv"), csv(out/"model_fit_counts.csv")
    if (len(fits) != 18 or fits.duplicated(["fold", "seed", "loss"]).any() or
            metrics.duplicated(["fold", "seed", "loss"]).any() or
            int(fits.actual_new_fits.sum()) != complete["new_network_fits"] or
            len(metrics) != complete["successful_networks"] or
            fits.status.eq("completed").sum() != len(metrics)):
        raise ValueError("Completion and fit inventories disagree.")
    expected = {(fold, seed, kind) for fold in FOLDS for seed in SEEDS for kind in LOSSES}
    if set(fits[["fold", "seed", "loss"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("Unexpected fit keys.")
    successful = set(fits.loc[fits.status.eq("completed"), ["fold", "seed", "loss"]].itertuples(index=False, name=None))
    if set(metrics[["fold", "seed", "loss"]].itertuples(index=False, name=None)) != successful:
        raise ValueError("Failed models must not receive completed validation predictions.")
    references = {fold: js(out/f"fold_{fold}"/"training_reference.json") for fold in FOLDS}
    frames, checks = recompute_predictions(out, metrics)
    summary, individual, paired = tabulate(metrics, fits)
    histories, convergence = training_curves(out, fits)
    report = out/"report"
    report.mkdir(parents=True, exist_ok=True)
    phases = verify_stage_diagnostics(out, frames, report)
    for name, table in (("validation_per_seed.csv", metrics), ("group_mean_sd.csv", summary),
                         ("EPL_minus_MSE_per_seed.csv", individual), ("EPL_minus_MSE_mean_sd.csv", paired),
                         ("fit_status_with_failures.csv", fits), ("prediction_metric_recomputation.csv", checks),
                         ("training_last50_changes.csv", convergence)):
        save(report, name, table)
    diagnostics_columns = ["fold", "seed", "loss", "false_alarm_count", "missed_high_count",
                           "n_negative_prediction", "peak_date", "peak_observed", "peak_prediction",
                           "maximum_prediction", "maximum_prediction_date", "global_peak_date_offset_days"]
    save(report, "prediction_diagnostics_per_seed.csv", metrics[diagnostics_columns])
    background = None
    if BACKGROUND.is_file():
        background = csv(BACKGROUND)
        background = background.loc[background["mode"].eq("delta_q75")&background.fold.isin(FOLDS)].copy()
        background["comparison_scope"] = "Historical 38-feature background, not a matched loss control"
        save(report, "context_38_features_not_matched.csv", background)
    artifacts = figures(report, frames, summary, metrics, histories)
    markdown(report, complete, summary, individual, paired, fits, references, convergence, background, metrics, phases)
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise RuntimeError(f"Input changed while reporting: {path}")
    receipt = dict(verified=True, report_new_fits=0, models_loaded=0, GAN_forward_calls=0,
                   raw_data_files_read=0, prediction_files_checked=len(frames),
                   maximum_metric_recomputation_error=float(checks.maximum_metric_error.max()) if len(checks) else 0.,
                   summary_rows=len(summary), paired_rows=len(individual),
                   fixed_seed=42, fixed_process_window=["2023-01-05", "2023-01-15"],
                   fixed_epoch=200, failures_preserved=True, negative_predictions_preserved=True,
                   input_files_unchanged=len(HASHES), input_sha256=HASHES,
                   background_38_features_is_not_matched_control=True,
                   figure_paths=artifacts,
                   output_sha256={str(path): sha(path) for path in report.rglob("*")
                                  if path.is_file() and path.name != "report_integrity_audit.json"})
    dump(report/"report_integrity_audit.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("verified", "report_new_fits", "prediction_files_checked",
                                                   "maximum_metric_recomputation_error", "summary_rows", "paired_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
