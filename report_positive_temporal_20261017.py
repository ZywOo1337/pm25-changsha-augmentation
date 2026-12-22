"""Zero-fit report of a shared positive link and inner temporal epoch choice.

The existing linear models are reused, while fixed200 and selected positive
outputs come from the same outer trajectories.  This script never loads model
weights, generates data, reads the source spreadsheet, or chooses an epoch.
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
DEFAULT_OUT = ROOT/"outputs/positive_temporal_20261017"
BACKGROUND = ROOT/"outputs/affine_composition_20261016/report/all45_groups_mean_sd.csv"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
LOSSES = ("MSE", "EPL")
STRATEGIES = ("linear_fixed200", "positive_fixed200", "positive_selected")
FLABEL = {"main": "主期", "historical_2020": "2020期", "historical_2021": "2021期"}
SLABEL = {"linear_fixed200": "原线性·200轮", "positive_fixed200": "非负·200轮", "positive_selected": "非负·内层选轮次"}
SCOLOR = {"linear_fixed200": "#777777", "positive_fixed200": "#0072B2", "positive_selected": "#D55E00"}
LCOLOR = {"MSE": "#0072B2", "EPL": "#D55E00"}
PACKAGES = (("positive_fixed200-linear_fixed200", "positive_fixed200", "linear_fixed200"),
            ("positive_selected-positive_fixed200", "positive_selected", "positive_fixed200"),
            ("positive_selected-linear_fixed200", "positive_selected", "linear_fixed200"))
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() in (".xlsx", ".pt", ".joblib", ".npz") or path.name == "supplied_data.csv":
        raise ValueError("Only saved result CSV/JSON files may enter this report.")
    digest = sha(path)
    if str(path) in HASHES and HASHES[str(path)] != digest:
        raise RuntimeError(f"A report input changed: {path}")
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def js(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def save(report, name, table):
    table.to_csv(report/name, index=False, encoding="utf-8-sig")


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{float(value):.{digits}f}"


def recompute_metrics(metrics):
    frames, receipts = {}, []
    for row in metrics.itertuples(index=False):
        path = Path(row.prediction_path).resolve()
        if not path.is_relative_to(ROOT/"outputs"):
            raise ValueError("Prediction paths must reference the saved project outputs.")
        frame = csv(path)
        frame["date"] = pd.to_datetime(frame.date)
        if (not frame.date.is_monotonic_increasing or frame.date.duplicated().any() or
                frame.date.max() > pd.Timestamp("2023-08-31")):
            raise ValueError("Only known saved validation periods may enter this report.")
        y, pred, lag = (frame[name].to_numpy(float) for name in
                        ("observed_pm25", "predicted_pm25", "observed_lag1"))
        if not np.isfinite(np.column_stack((y, pred, lag))).all():
            raise ValueError("Do not hide or remove nonfinite predictions.")
        error, high, delta = pred-y, y > 75, y-lag
        values = dict(n=len(y), rmse_all=float(np.sqrt(np.mean(error**2))), mae=float(abs(error).mean()),
                      r2=float(1.-np.sum(error**2)/np.sum((y-y.mean())**2)),
                      false_alarm_count=int(((pred > 75)&~high).sum()),
                      missed_high_count=int(((pred <= 75)&high).sum()),
                      n_negative_prediction=int((pred < 0).sum()))
        for name, mask in (("high", high), ("clean", ~high), ("gt115", y > 115),
                           ("gt150", y > 150), ("high_rise", high&(delta > 0)),
                           ("high_fall", high&(delta < 0))):
            e = error[mask]
            values["n_"+name] = int(mask.sum())
            values["rmse_"+name] = float(np.sqrt(np.mean(e**2))) if len(e) else np.nan
            values["mae_"+name] = float(abs(e).mean()) if len(e) else np.nan
            values["bias_"+name] = float(e.mean()) if len(e) else np.nan
        peak, maximum = int(y.argmax()), int(pred.argmax())
        values.update(below_fraction_high=float((error[high] < 0).mean()),
                      peak_observed=float(y[peak]), peak_prediction=float(pred[peak]),
                      maximum_prediction=float(pred[maximum]),
                      global_peak_date_offset_days=int((frame.date.iloc[maximum]-frame.date.iloc[peak]).days))
        errors = []
        for name, expected in values.items():
            actual = float(getattr(row, name))
            if pd.isna(expected):
                if not pd.isna(actual):
                    raise ValueError("Defined metric for an empty group.")
            else:
                errors.append(abs(actual-expected))
        maximum_error = float(max(errors, default=0.))
        if (maximum_error > 1e-9 or pd.Timestamp(row.peak_date) != frame.date.iloc[peak] or
                pd.Timestamp(row.maximum_prediction_date) != frame.date.iloc[maximum]):
            raise ValueError(f"Prediction/metric disagreement: {row.fold}/{row.seed}/{row.strategy}/{row.loss}")
        key = row.fold, int(row.seed), row.strategy, row.loss
        frames[key] = frame
        receipts.append(dict(fold=row.fold, seed=int(row.seed), strategy=row.strategy, loss=row.loss,
                             maximum_metric_error=maximum_error, n=len(frame),
                             minimum_prediction=float(pred.min()), n_negative_prediction=values["n_negative_prediction"]))
    for fold in FOLDS:
        available = [frame for (name, _, _, _), frame in frames.items() if name == fold]
        if available:
            for frame in available[1:]:
                pd.testing.assert_series_equal(frame.date, available[0].date, check_names=False)
                np.testing.assert_array_equal(frame.observed_pm25, available[0].observed_pm25)
                np.testing.assert_array_equal(frame.observed_lag1, available[0].observed_lag1)
    return frames, pd.DataFrame(receipts)


def summary_and_pairs(metrics):
    excluded = {"seed", "epochs", "epoch", "selected_epoch", "gamma_raw", "gamma_normalized", "reused_old_reference"}
    numeric = [key for key in metrics if key not in excluded and pd.api.types.is_numeric_dtype(metrics[key])]
    summaries = []
    for fold in FOLDS:
        for strategy in STRATEGIES:
            for kind in LOSSES:
                sub = metrics.loc[metrics.fold.eq(fold)&metrics.strategy.eq(strategy)&metrics.loss.eq(kind)]
                row = dict(fold=fold, strategy=strategy, loss=kind, n_expected=3, n_available=len(sub))
                for key in numeric:
                    row[key+"_mean"] = float(sub[key].mean()) if len(sub) else np.nan
                    row[key+"_sd"] = float(sub[key].std(ddof=1)) if len(sub) > 1 else np.nan
                summaries.append(row)
    indexed = metrics.set_index(["fold", "seed", "strategy", "loss"])
    pairs = []

    def record(fold, seed, target, reference, label, family, fixed_loss=None, fixed_strategy=None):
        have_a, have_b = target in indexed.index, reference in indexed.index
        row = dict(fold=fold, seed=seed, contrast=label, family=family,
                   fixed_loss=fixed_loss, fixed_strategy=fixed_strategy,
                   target_strategy=target[2], target_loss=target[3], reference_strategy=reference[2],
                   reference_loss=reference[3], target_available=have_a, reference_available=have_b,
                   complete_pair=have_a and have_b)
        for key in numeric:
            a = float(indexed.loc[target, key]) if have_a else np.nan
            b = float(indexed.loc[reference, key]) if have_b else np.nan
            row["target_"+key], row["reference_"+key] = a, b
            row["difference_"+key] = a-b if row["complete_pair"] else np.nan
            if key.startswith("rmse_") or key == "mae":
                row["percent_"+key] = 100.*(a-b)/b if row["complete_pair"] and b != 0 else np.nan
        row["strict_guard_passed"] = bool(row["complete_pair"] and
            row["difference_rmse_high"] < -1e-10 and row["difference_rmse_all"] <= 1e-10 and
            row["difference_rmse_clean"] <= 1e-10)
        pairs.append(row)

    for fold in FOLDS:
        for seed in SEEDS:
            for kind in LOSSES:
                for label, target, reference in PACKAGES:
                    record(fold, seed, (fold, seed, target, kind), (fold, seed, reference, kind),
                           label, "same_loss_package", fixed_loss=kind)
            for strategy in STRATEGIES:
                record(fold, seed, (fold, seed, strategy, "EPL"), (fold, seed, strategy, "MSE"),
                       "EPL-MSE", "same_strategy_loss", fixed_strategy=strategy)
    pairs = pd.DataFrame(pairs)
    group_keys = ["fold", "family", "contrast", "fixed_loss", "fixed_strategy"]
    difference_columns = [name for name in pairs if name.startswith(("difference_", "percent_"))]
    aggregate = []
    for key, sub in pairs.groupby(group_keys, sort=False, dropna=False):
        valid = sub.loc[sub.complete_pair]
        row = dict(zip(group_keys, key), n_expected=3, n_complete_pairs=len(valid),
                   strict_guard_passed=int(valid.strict_guard_passed.sum()),
                   ordinary_RMSE_increased_count=int((valid.difference_rmse_clean > 1e-10).sum()))
        for name in difference_columns:
            row[name+"_mean"] = float(valid[name].mean()) if len(valid) else np.nan
            row[name+"_sd"] = float(valid[name].std(ddof=1)) if len(valid) > 1 else np.nan
        aggregate.append(row)
    return pd.DataFrame(summaries), pairs, pd.DataFrame(aggregate)


def inner_history_path(out, fold, seed, kind):
    path = out/f"fold_{fold}"/"inner"/f"seed_{seed}"/kind/"training_history.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Expected the saved training-only inner curve: {path}")
    return path


def verify_epoch_choices(out, decisions):
    histories, receipts = {}, []
    if len(decisions) != 18 or decisions.duplicated(["fold", "seed", "loss"]).any():
        raise ValueError("All18 training-only epoch decisions must be retained.")
    for row in decisions.itertuples(index=False):
        history = csv(inner_history_path(out, row.fold, int(row.seed), row.loss))
        if (len(history) != 200 or not np.array_equal(history.epoch.to_numpy(int), np.arange(1, 201)) or
                not np.isfinite(history[["inner_rmse_all", "inner_rmse_high", "inner_rmse_clean"]].to_numpy(float)).all()):
            raise ValueError("Invalid saved inner temporal validation curve.")
        epoch = int(np.argmin(history.inner_rmse_all.to_numpy(float)))+1
        if epoch != int(row.selected_epoch):
            raise ValueError("The saved choice is not the first minimum inner overall RMSE.")
        selected = history.loc[history.epoch.eq(epoch)].iloc[0]
        for metric in ("inner_rmse_all", "inner_rmse_high", "inner_rmse_clean"):
            np.testing.assert_allclose(float(getattr(row, metric)), float(selected[metric]), atol=1e-10, rtol=1e-12)
        histories[row.fold, int(row.seed), row.loss] = history
        receipts.append(dict(fold=row.fold, seed=int(row.seed), loss=row.loss,
                             selected_epoch=epoch, earliest_training_only_minimum_verified=True))
    return histories, pd.DataFrame(receipts)


def figures(report, frames, summary, metrics, histories, decisions):
    style()
    folder = report/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    mm, paths = 1/25.4, []
    fig, axes = plt.subplots(3, 3, figsize=(178*mm, 148*mm), sharex=True, sharey="col")
    fig.subplots_adjust(left=.14, right=.985, bottom=.085, top=.91, wspace=.30, hspace=.20)
    metrics3 = ("rmse_high", "rmse_all", "rmse_clean")
    for row_index, strategy in enumerate(STRATEGIES):
        for col_index, metric in enumerate(metrics3):
            ax = axes[row_index, col_index]
            for kind, offset, marker in (("MSE", -.06, "o"), ("EPL", .06, "s")):
                points, errors = [], []
                for fold in FOLDS:
                    row = summary.loc[summary.fold.eq(fold)&summary.strategy.eq(strategy)&summary.loss.eq(kind)].iloc[0]
                    points.append(row[metric+"_mean"])
                    errors.append(row[metric+"_sd"] if pd.notna(row[metric+"_sd"]) else 0.)
                ax.errorbar(np.arange(3)+offset, points, yerr=errors, marker=marker, ms=3.2,
                            ls="--" if kind == "EPL" else "-", color=LCOLOR[kind],
                            lw=.8, elinewidth=.6, capsize=1.6, label=kind)
            ax.set_xticks(range(3), [FLABEL[fold] for fold in FOLDS], fontproperties=cjk(7))
            ax.set_xlim(-.3, 2.3)
            if row_index == 0:
                ax.set_title(("高值RMSE", "整体RMSE", "普通日RMSE")[col_index], fontproperties=cjk(8))
            if col_index == 0:
                ax.set_ylabel(SLABEL[strategy]+"\nRMSE / (μg·m⁻³)", fontproperties=cjk(7.5))
            ax.text(.02, 1.02, f"({chr(97+row_index*3+col_index)})", transform=ax.transAxes,
                    va="bottom", ha="left", fontsize=7, clip_on=False)
            axes_style(ax)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.56, .995), ncol=2)
    paths += save_figure(fig, folder, "Fig01_三策略三期整体高值普通日误差")

    fixed = {(strategy, kind): frames.get(("main", 42, strategy, kind)) for strategy in STRATEGIES for kind in LOSSES}
    available = [frame for frame in fixed.values() if frame is not None]
    low = min(0., min(float(frame[["observed_pm25", "predicted_pm25"]].min().min()) for frame in available))
    high = max(250., max(float(frame[["observed_pm25", "predicted_pm25"]].max().max()) for frame in available))
    lower, upper = np.floor(low/50.)*50., np.ceil(high/50.)*50.
    fig, axes = plt.subplots(2, 3, figsize=(178*mm, 128*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.99, bottom=.16, top=.93, wspace=.18, hspace=.15)
    for i, kind in enumerate(LOSSES):
        for j, strategy in enumerate(STRATEGIES):
            ax, frame = axes[i, j], fixed[strategy, kind]
            ax.plot([lower, upper], [lower, upper], color="black", ls=(0, (4, 3)), lw=.75)
            if frame is None:
                ax.text(.5, .5, "未完成", transform=ax.transAxes, ha="center", fontproperties=cjk(7))
            else:
                high_mask = frame.observed_pm25 > 75
                ax.scatter(frame.loc[~high_mask, "observed_pm25"], frame.loc[~high_mask, "predicted_pm25"],
                           s=5, color="#AAAAAA", edgecolors="none", alpha=.6)
                ax.scatter(frame.loc[high_mask, "observed_pm25"], frame.loc[high_mask, "predicted_pm25"],
                           s=14, facecolors="none", edgecolors="black", linewidths=.6)
                row = metrics.loc[metrics.fold.eq("main")&metrics.seed.eq(42)&metrics.strategy.eq(strategy)&metrics.loss.eq(kind)].iloc[0]
                ax.text(.04, .96, "R² = "+fmt(row.r2, 3)+"\nRMSE = "+fmt(row.rmse_all)+
                        "\n高值 = "+fmt(row.rmse_high), transform=ax.transAxes, va="top", fontproperties=cjk(6))
            if i == 0:
                ax.set_title(SLABEL[strategy], fontproperties=cjk(7.5), pad=5)
            if j == 0:
                ax.set_ylabel(kind+" 估计浓度 / (μg·m⁻³)", fontproperties=cjk(7))
            if i == 1:
                ax.set_xlabel("观测浓度 / (μg·m⁻³)", fontproperties=cjk(7))
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            ax.set_aspect("equal", adjustable="box")
            tick = 100. if upper-lower > 300 else 50.
            ticks = np.unique(np.r_[lower, np.arange(0., upper+.1, tick), upper])
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            axes_style(ax)
    handles = [Line2D([], [], marker="o", ls="none", color="#AAAAAA", ms=3, label="观测值 ≤75"),
               Line2D([], [], marker="o", ls="none", mfc="none", mec="black", ms=3.5, label="观测值 >75"),
               Line2D([], [], color="black", ls=(0, (4, 3)), lw=.75, label="1∶1线")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.55, .02), ncol=3, prop=cjk(6.5))
    paths += save_figure(fig, folder, "Fig02_主期seed42三策略两损失散点")

    fig, axes = plt.subplots(1, 2, figsize=(178*mm, 80*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.985, bottom=.21, top=.78, wspace=.16)
    figure_rows, values = [], []
    for ax, kind in zip(axes, LOSSES):
        reference = fixed["linear_fixed200", kind]
        selection = reference.date.between("2023-01-05", "2023-01-15")
        if selection.sum() != 11:
            raise ValueError("The fixed January 5--15 process window must remain unchanged.")
        ax.plot(reference.loc[selection, "date"], reference.loc[selection, "observed_pm25"],
                color="black", marker="o", ms=2.7, lw=1.1, label="观测")
        values.extend(reference.loc[selection, "observed_pm25"].tolist())
        for strategy, marker, ls in zip(STRATEGIES, ("s", "^", "v"), (":", "--", "-")):
            frame = fixed[strategy, kind]
            if frame is None:
                ax.plot([], [], color=SCOLOR[strategy], ls=ls, label=SLABEL[strategy]+"（未完成）")
                continue
            interval = frame.loc[frame.date.between("2023-01-05", "2023-01-15")]
            ax.plot(interval.date, interval.predicted_pm25, color=SCOLOR[strategy],
                    marker=marker, ls=ls, ms=2.5, lw=.9, label=SLABEL[strategy])
            values.extend(interval.predicted_pm25.tolist())
            figure_rows.extend(dict(date=str(row.date.date()), seed=42, strategy=strategy, loss=kind,
                                    observed_pm25=float(row.observed_pm25), predicted_pm25=float(row.predicted_pm25))
                               for row in interval.itertuples(index=False))
        ax.set_title(kind, loc="left", pad=5)
        ax.set_xlim(pd.Timestamp("2023-01-04 12:00"), pd.Timestamp("2023-01-15 12:00"))
        ax.set_xticks(pd.to_datetime(["2023-01-05", "2023-01-10", "2023-01-15"]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_xlabel("日期（2023年）", fontproperties=cjk(7.5))
        axes_style(ax)
    axes[0].set_ylabel("PM₂.₅ / (μg·m⁻³)")
    axes[0].set_ylim(min(0., np.floor(min(values)/50.)*50.), max(250., np.ceil(max(values)/50.)*50.))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .99), ncol=2, prop=cjk(6.5))
    paths += save_figure(fig, folder, "Fig03_主期seed42固定Jan05至15过程")
    save(report, "Fig03_固定窗口绘图数据.csv", pd.DataFrame(figure_rows))

    fig, axes = plt.subplots(3, 2, figsize=(172*mm, 144*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.985, bottom=.075, top=.90, wspace=.18, hspace=.22)
    seed_color = {42: "#0072B2", 2026: "#D55E00", 3407: "#009E73"}
    for i, fold in enumerate(FOLDS):
        for j, kind in enumerate(LOSSES):
            ax = axes[i, j]
            for seed in SEEDS:
                history = histories[fold, seed, kind]
                choice = decisions.loc[decisions.fold.eq(fold)&decisions.seed.eq(seed)&decisions.loss.eq(kind)].iloc[0]
                ax.plot(history.epoch, history.inner_rmse_all, color=seed_color[seed], lw=.7, label=str(seed))
                ax.scatter([choice.selected_epoch], [choice.inner_rmse_all], color=seed_color[seed], s=11, zorder=4)
            ax.set_xlim(1, 200)
            ax.set_title(FLABEL[fold]+" · "+kind, loc="left", fontproperties=cjk(7.5))
            if j == 0:
                ax.set_ylabel("内层整体RMSE / (μg·m⁻³)", fontproperties=cjk(7))
            if i == 2:
                ax.set_xlabel("Epoch")
            axes_style(ax)
    seed_handles, seed_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(seed_handles, ["Seed "+label for label in seed_labels], loc="upper center",
               bbox_to_anchor=(.54, .995), ncol=3, fontsize=6.5)
    paths += save_figure(fig, folder, "Fig04_训练内时间验证与冻结epoch")

    fig, axes = plt.subplots(1, 2, figsize=(166*mm, 74*mm), sharey=True)
    fig.subplots_adjust(left=.10, right=.985, bottom=.20, top=.79, wspace=.16)
    main = metrics.loc[metrics.fold.eq("main")]
    truth = float(main.peak_observed.iloc[0])
    for ax, kind in zip(axes, LOSSES):
        ax.axhline(truth, color="black", ls=(0, (4, 3)), lw=.8, label="观测 "+fmt(truth, 1))
        for index, seed in enumerate(SEEDS):
            for strategy, offset, marker in zip(STRATEGIES, (-.14, 0., .14), ("o", "s", "^")):
                row = main.loc[main.seed.eq(seed)&main.loss.eq(kind)&main.strategy.eq(strategy)]
                if len(row):
                    ax.scatter(index+offset, row.peak_prediction.iloc[0], color=SCOLOR[strategy],
                               marker=marker, s=20, label=SLABEL[strategy] if index == 0 else None)
        ax.set_xticks(range(3), [str(seed) for seed in SEEDS])
        ax.set_xlim(-.4, 2.4)
        ax.set_xlabel("Seed")
        ax.set_title(kind, loc="left")
        ax.set_ylim(min(0., np.floor(float(main.peak_prediction.min())/50.)*50.),
                    max(250., np.ceil(float(main.peak_prediction.max())/50.)*50.))
        axes_style(ax)
    axes[0].set_ylabel("实际峰日估计浓度 / (μg·m⁻³)", fontproperties=cjk(7.5))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.54, .995), ncol=2, prop=cjk(6.5))
    paths += save_figure(fig, folder, "Fig05_主期三seed实际峰日估计")
    return paths


def write_markdown(report, metrics, summary, pairs, aggregate, decisions, fits, background):
    lines = ["# 共同非负输出与训练内时间验证", "",
             "本轮保留26列输入、MLP 64/32 ReLU、CPU float64及既定MSE/EPL目标。"
             "新输出为训练跨度×softplus(latent+训练均值锚定offset)，不设浓度上限、不做事后clip。"
             "该修改同时改变输出链接、初始输出功能和梯度几何，不能相对旧线性模型归因为单独的物理域层效果，"
             "也不能称为新增化学机理。latent=0锚定训练均值，不代表随机初态的实际预测均值恰好等于它。", "",
             "新增36次网络拟合：18次内层训练和18次完整外层200epoch轨迹。"
             "每条外层轨迹在冻结selected_epoch保存状态，并同时保留fixed200，selected不是另外18次独立拟合。"
             "旧linear_fixed200的18个模型只复用。两个损失逐值共享相应的初始weights/bias与epoch排列。", "",
             "内层验证从外层训练截止日倒推364天开始，至该截止日共365天；fit_end=inner_val_start−8天，保留7天间隔。"
             "X缩放、γ、目标跨度及offset均只由内层拟合前缀估计；内层按整体RMSE的最早精确最小epoch选择，"
             "不按高值、普通日或外层表现选epoch。验证历史允许使用已观测的间隔日和先前验证日。"
             "具体日期和选择规则以冻结protocol/epoch_decisions为准。", "",
             "以下计数覆盖同城嵌套的预定时期和seed，只作描述，不能解释为独立数据显著性。"]
    for kind in LOSSES:
        final_vs_linear = pairs.loc[pairs.family.eq("same_loss_package")&pairs.fixed_loss.eq(kind)&
                                     pairs.contrast.eq("positive_selected-linear_fixed200")]
        selected_vs_fixed = pairs.loc[pairs.family.eq("same_loss_package")&pairs.fixed_loss.eq(kind)&
                                      pairs.contrast.eq("positive_selected-positive_fixed200")]
        lines += [f"{kind}：非负selected相对原线性200有{int(final_vs_linear.strict_guard_passed.sum())}/9组满足"
                  "高值改善且整体/普通日不升；"
                  f"相对非负fixed200为{int(selected_vs_fixed.strict_guard_passed.sum())}/9组。"]
    positive = metrics.loc[metrics.strategy.ne("linear_fixed200")]
    lines += [f"非负策略的{len(positive)}组外层评价中，负预测数不为0的组数为"
              f"{int(positive.n_negative_prediction.ne(0).sum())}。域合法性与精度收益分别检验，不能互相替代。", ""]
    selected_loss_pairs = pairs.loc[pairs.family.eq("same_strategy_loss")&pairs.fixed_strategy.eq("positive_selected")]
    clean_worse = int(selected_loss_pairs.difference_rmse_clean.gt(1e-10).sum())
    strict_pass = int(selected_loss_pairs.strict_guard_passed.sum())
    def group(fold, strategy, kind):
        return summary.loc[summary.fold.eq(fold)&summary.strategy.eq(strategy)&summary.loss.eq(kind)].iloc[0]
    main_old = group("main", "linear_fixed200", "MSE")
    main_mse = group("main", "positive_selected", "MSE")
    main_epl = group("main", "positive_selected", "EPL")
    lines += ["## 本轮结果", "",
              "训练流程的改善最稳定：采用共同非负输出与训练内选轮次后，主期MSE的整体/高值/普通日RMSE由"
              f"{fmt(main_old.rmse_all_mean)}/{fmt(main_old.rmse_high_mean)}/{fmt(main_old.rmse_clean_mean)}降为"
              f"{fmt(main_mse.rmse_all_mean)}/{fmt(main_mse.rmse_high_mean)}/{fmt(main_mse.rmse_clean_mean)}。"
              "这是整套流程相对旧线性200轮的已见时段点估计，不能将收益全部归因于非负链接。", "",
              f"损失函数的代价仍在：同为非负selected时，EPL在{clean_worse}/9个配对中普通日RMSE上升，严格条件通过"
              f"{strict_pass}/9；三期平均高值RMSE均低于MSE，但平均整体RMSE均更高。"
              f"主期MSE→EPL为整体{fmt(main_mse.rmse_all_mean)}→{fmt(main_epl.rmse_all_mean)}、"
              f"高值{fmt(main_mse.rmse_high_mean)}→{fmt(main_epl.rmse_high_mean)}、"
              f"普通日{fmt(main_mse.rmse_clean_mean)}→{fmt(main_epl.rmse_clean_mean)}，因此尚未解决高值与普通日的权衡。", "",
              "主期实际峰值231.2仍明显低估。非负selected的EPL三seed峰日估计为147.32、159.00、151.91，"
              "MSE为113.36、131.65、132.30；这六个模型的全期最大预测均落在1月11日，实际峰日在1月10日。"
              "高值平均误差改善不能等同于峰幅、峰时均已解决。", "",
              "项目强背景仍须保留：旧38列delta_q75真实数据流程主期整体/高值/普通日RMSE为12.74/35.27/9.65。"
              "本轮非负selected MSE只有普通日低于这一数值，整体和高值仍较高；EPL三项均较高。"
              "输入与架构不同，不能作匹配因果比较，也不能将相对较弱线性MLP的改善称为项目新最佳。", "",
             "## 全部均值与SD", "",
             "各seed分别计算后取均值±样本SD，单位μg·m⁻³；SD不是独立数据重复的不确定性。"
             "高值统一为观测>75，普通日≤75，与EPL训练γ不同。", "",
             "|时期|策略|损失|完成seed数|整体RMSE|高值RMSE|普通日RMSE|负预测数均值|",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        values = []
        for name in ("rmse_all", "rmse_high", "rmse_clean"):
            values.append("未完成" if row.n_available == 0 else fmt(getattr(row, name+"_mean"))+" ± "+fmt(getattr(row, name+"_sd")))
        lines.append(f"|{FLABEL[row.fold]}|{SLABEL[row.strategy]}|{row.loss}|{row.n_available}/3|"+
                     "|".join(values)+f"|{fmt(row.n_negative_prediction_mean, 1)}|")
    lines += ["", "## 同损失的流程配对", "",
              "差值=前者−后者。严格条件：高值RMSE下降，同时整体和普通日RMSE均不升。"
              "非负200−线性200比较的是链接/offset/初态功能的组合；非负selected−非负200比较同一外层轨迹的冻结epoch选择。"
              "非负selected−线性200是整套流程比较，不是单因素归因。", "",
              "|时期|配对|损失|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|严格通过seed数|",
              "|---|---|---|---:|---:|---:|---:|"]
    for row in aggregate.loc[aggregate.family.eq("same_loss_package")].itertuples(index=False):
        label = row.contrast.replace("positive_selected", "非负selected").replace("positive_fixed200", "非负200").replace("linear_fixed200", "线性200")
        lines.append(f"|{FLABEL[row.fold]}|{label}|{row.fixed_loss}|{fmt(row.difference_rmse_all_mean)}|"
                     f"{fmt(row.difference_rmse_high_mean)}|{fmt(row.difference_rmse_clean_mean)}|"
                     f"{row.strict_guard_passed}/{row.n_complete_pairs}|")
    lines += ["", "## 各策略内的EPL−MSE", "", "|时期|策略|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|严格通过seed数|",
              "|---|---|---:|---:|---:|---:|"]
    for row in aggregate.loc[aggregate.family.eq("same_strategy_loss")].itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{SLABEL[row.fixed_strategy]}|{fmt(row.difference_rmse_all_mean)}|"
                     f"{fmt(row.difference_rmse_high_mean)}|{fmt(row.difference_rmse_clean_mean)}|"
                     f"{row.strict_guard_passed}/{row.n_complete_pairs}|")
    lines += ["", "全部81个逐seed配对与27组差值汇总保留在CSV，不能只展示有利期或有利seed。"
              "一个条件通过是当前已见时期上的点估计记录，不自动等于显著、可部署或新盲测验证。", "",
              "## 冻结的内层epoch", "", "|时期|seed|损失|selected epoch|内层整体RMSE|内层高值RMSE|内层普通日RMSE|",
              "|---|---:|---|---:|---:|---:|---:|"]
    for row in decisions.itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{row.seed}|{row.loss}|{row.selected_epoch}|{fmt(row.inner_rmse_all)}|"
                     f"{fmt(row.inner_rmse_high)}|{fmt(row.inner_rmse_clean)}|")
    lines += ["", "选择来自内层整体RMSE，而不是高值收益最大化；内层与外层样本量、统计参考和时段不同，"
              "选择出的epoch并不保证在完整外层训练上最优。fixed200和selected来自同一轨迹，不能当作独立重复。", "",
              "## 高值上涨、回落与主峰", "", "|时期|策略|损失|上涨RMSE|回落RMSE|高值偏差|",
              "|---|---|---|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        lines.append(f"|{FLABEL[row.fold]}|{SLABEL[row.strategy]}|{row.loss}|{fmt(row.rmse_high_rise_mean)}|"
                     f"{fmt(row.rmse_high_fall_mean)}|{fmt(row.bias_high_mean)}|")
    lines += ["", "主期实际峰日固定为2023年1月10日，观测231.2。下表保留全部三seed，"
              "峰日估计不同于全期最大预测，不平均日期来宣称峰时改善。", "",
              "|seed|策略|损失|实际峰日估计|全期最大预测日期|误报数|漏报数|负预测数|",
              "|---|---|---|---:|---|---:|---:|---:|"]
    for row in metrics.loc[metrics.fold.eq("main")].itertuples(index=False):
        lines.append(f"|{row.seed}|{SLABEL[row.strategy]}|{row.loss}|{fmt(row.peak_prediction)}|"
                     f"{row.maximum_prediction_date}|{row.false_alarm_count}|{row.missed_high_count}|{row.n_negative_prediction}|")
    if background is not None:
        labels = {"real_only": "真实数据", "bootstrap": "重采样", "parent_epoch100": "既有约束GAN"}
        lines += ["", "## 已有38列强流程背景（非匹配对照）", "",
                  "以下旧delta_q75流程含不同输入、回归器与组合组件，只提供项目背景，不能用于本轮链接、epoch或EPL单因素归因。", "",
                  "|时期|旧数据臂|整体RMSE|高值RMSE|普通日RMSE|", "|---|---|---:|---:|---:|"]
        for row in background.itertuples(index=False):
            lines.append(f"|{FLABEL[row.fold]}|{labels.get(row.arm, row.arm)}|{fmt(row.rmse_all_mean)}|"
                         f"{fmt(row.rmse_high_mean)}|{fmt(row.rmse_clean_mean)}|")
        lines += ["", "旧真实数据臂的3个展示seed位置仅对应1次实际拟合，不能当作3次独立训练。"]
    lines += ["", "## 图与解释边界", "",
              "图1及全部逐seed配对为主要证据。图2六个散点面板、图3过程均固定主期seed42；共同轴限保留旧线性负值，"
              "没有事后投影为0。过程窗口固定2023年1月5—15日，不按新结果换窗口。图4为训练内时间验证及已冻结选择，"
              "图5展示实际主峰日的全部三个seed，不以单例代表总体。", "",
              "输出非负只保证浓度域，并不保证高值准确、误报减少或已模拟输送反应。无GAN、无EWT、无新增化学守恒。"
              "同城嵌套训练与重叠验证不构成独立地区重复；这些日期已反复查看，仅为探索性实验，未读取2023年9月之后新数值。"
              "当前任务仍为使用当日环境与截至前日历史的当日估计，不是多日自由递推预报。"
              "最终插补数据按用户指定使用，本轮不能认证上游CTGAN独立性，也不自动采用模型或宣布创新成立。", ""]
    (report/"完整结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    completion = js(out/"run_complete.json")
    if not completion.get("completed"):
        raise ValueError("Wait for the completed run and independent audit.")
    metrics, decisions = csv(out/"validation_metrics.csv"), csv(out/"epoch_decisions.csv")
    fits = csv(out/"model_fit_counts.csv")
    if (len(fits) != 36 or int(fits.actual_new_fits.sum()) != 36 or
            fits.stage.value_counts().to_dict() != {"inner": 18, "outer": 18}):
        raise ValueError("Expected18 inner and18 outer actual fits; selected states are not new fits.")
    expected = {(fold, seed, strategy, kind) for fold in FOLDS for seed in SEEDS for strategy in STRATEGIES for kind in LOSSES}
    actual = set(metrics[["fold", "seed", "strategy", "loss"]].itertuples(index=False, name=None))
    if len(metrics) != 54 or actual != expected:
        raise ValueError("All54 frozen comparisons, including reused linear predictions, must be retained.")
    frames, recomputation = recompute_metrics(metrics)
    summary, pairs, aggregate = summary_and_pairs(metrics)
    histories, choice_receipts = verify_epoch_choices(out, decisions)
    report = out/"report"
    report.mkdir(parents=True, exist_ok=True)
    for name, table in (("validation_per_seed.csv", metrics), ("group_mean_sd.csv", summary),
                         ("matched_contrasts_per_seed.csv", pairs), ("matched_contrasts_mean_sd.csv", aggregate),
                         ("epoch_decisions.csv", decisions), ("epoch_selection_recomputation.csv", choice_receipts),
                         ("prediction_metric_recomputation.csv", recomputation), ("actual_fit_inventory.csv", fits)):
        save(report, name, table)
    for family in ("same_loss_package", "same_strategy_loss"):
        save(report, family+"_per_seed.csv", pairs.loc[pairs.family.eq(family)])
        save(report, family+"_mean_sd.csv", aggregate.loc[aggregate.family.eq(family)])
    diagnostics = ["fold", "seed", "strategy", "loss", "false_alarm_count", "missed_high_count", "n_negative_prediction",
                   "peak_date", "peak_observed", "peak_prediction", "maximum_prediction", "maximum_prediction_date", "global_peak_date_offset_days"]
    save(report, "peak_false_alarm_and_negative_per_seed.csv", metrics[diagnostics])
    background = None
    if BACKGROUND.is_file():
        background = csv(BACKGROUND)
        background = background.loc[background["mode"].eq("delta_q75")&background.fold.isin(FOLDS)].copy()
        save(report, "context_38_features_not_matched.csv", background)
    artifacts = figures(report, frames, summary, metrics, histories, decisions)
    write_markdown(report, metrics, summary, pairs, aggregate, decisions, fits, background)
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise RuntimeError(f"A source changed during reporting: {path}")
    receipt = dict(verified=True, actual_new_fits=0, models_loaded=0, GAN_forward_calls=0,
                   raw_data_files_read=0, prediction_files_checked=len(frames),
                   maximum_metric_recomputation_error=float(recomputation.maximum_metric_error.max()),
                   summary_rows=len(summary), paired_rows=len(pairs), contrast_summary_rows=len(aggregate),
                   training_only_epoch_decisions_rechecked=len(choice_receipts),
                   selected_states_are_not_new_fits=True, previous_linear_networks_reused=18,
                   positive_network_fits_in_experiment=36, fixed_plot_seed=42,
                   fixed_process_window=["2023-01-05", "2023-01-15"],
                   negative_linear_predictions_not_hidden=True,
                   input_sha256=HASHES, figure_paths=artifacts,
                   output_sha256={str(path): sha(path) for path in report.rglob("*")
                                  if path.is_file() and path.name != "report_integrity_audit.json"})
    dump(report/"report_integrity_audit.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("verified", "actual_new_fits", "prediction_files_checked",
                                                   "maximum_metric_recomputation_error", "summary_rows", "paired_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
