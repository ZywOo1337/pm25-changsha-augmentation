"""Zero-fit tables and fixed scientific figures for the augmentation study.

Only completed experiment outputs and an explicitly separate saved 38-feature
background summary are read.  No model loading, fitting, generation or raw
spreadsheet reading occurs.  Missing qualification arms remain visible.
"""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs" / "augmentation_mechanism_20261016"
BACKGROUND = ROOT / "outputs" / "affine_composition_20261016" / "report" / "all45_groups_mean_sd.csv"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
ARMS = ("R", "B", "G", "G_S")
CONTRASTS = (("B-R", "B", "R"), ("G-B", "G", "B"), ("G_S-G", "G_S", "G"))
FOLD_LABEL = {"main": "主期", "historical_2020": "2020期", "historical_2021": "2021期"}
ARM_LABEL = {"R": "R 真实数据", "B": "B 重采样", "G": "G 条件GAN", "G_S": "G+S 过程筛选"}
COLORS = {"R": "#555555", "B": "#0072B2", "G": "#D55E00", "G_S": "#009E73"}
DISPLAY_METRICS = ("rmse_all", "rmse_high", "rmse_clean", "bias_high", "mae", "r2",
                   "false_alarm_count", "missed_high_count", "peak_prediction")
HASHES = {}


def cjk_font(size=7.5):
    # The verified SimSun face contains Chinese; Times supplies superscript
    # minus, which is absent from SimSun.  Ordinary text allows font fallback
    # whereas a mixed CJK/mathtext string can incorrectly select STIX alone.
    findfont(FontProperties(family="SimSun"), fallback_to_default=False)
    return FontProperties(family=["SimSun", "Times New Roman"], size=size)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() in (".xlsx", ".joblib", ".pt") or path.name == "supplied_data.csv":
        raise ValueError("The report may read saved results, not source data or models.")
    digest = sha(path)
    if str(path) in HASHES and HASHES[str(path)] != digest:
        raise RuntimeError(f"An input changed while reporting: {path}")
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def js(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def save_csv(report, name, frame):
    frame.to_csv(report/name, index=False, encoding="utf-8-sig")


def fmt(value, digits=2):
    return "—" if pd.isna(value) else f"{float(value):.{digits}f}"


def fmt_mean_sd(row, metric):
    if int(row.n_available) == 0:
        return "未完成"
    mean, sd = row[metric+"_mean"], row[metric+"_sd"]
    return fmt(mean) if pd.isna(sd) else f"{fmt(mean)} ± {fmt(sd)}"


def recompute_predictions(out, metrics):
    frames, audit = {}, []
    for row in metrics.itertuples(index=False):
        path = out/f"fold_{row.fold}"/f"seed_{int(row.seed)}"/f"arm_{row.arm}"/"predictions.csv"
        frame = csv(path)
        needed = {"date", "observed_pm25", "predicted_pm25", "observed_lag1"}
        if not needed.issubset(frame.columns):
            raise ValueError(f"Prediction schema missing columns: {path}")
        frame["date"] = pd.to_datetime(frame.date)
        if (not frame.date.is_monotonic_increasing or frame.date.duplicated().any() or
                frame.date.max() > pd.Timestamp("2023-08-31")):
            raise ValueError("Only the saved known validation periods may be reported.")
        y, pred = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
        if not np.isfinite(frame[["observed_pm25", "predicted_pm25", "observed_lag1"]].to_numpy(float)).all():
            raise ValueError(f"Nonfinite saved predictions: {path}")
        error, high = pred-y, y > 75
        clean = ~high
        at_peak = int(y.argmax())
        values = dict(
            n=len(y), n_high=int(high.sum()), n_clean=int(clean.sum()),
            rmse_all=float(np.sqrt(np.mean(error**2))),
            rmse_high=float(np.sqrt(np.mean(error[high]**2))),
            rmse_clean=float(np.sqrt(np.mean(error[clean]**2))),
            bias_high=float(error[high].mean()), mae=float(abs(error).mean()),
            r2=float(1.-np.sum(error**2)/np.sum((y-y.mean())**2)),
            false_alarm_count=int(((pred > 75)&clean).sum()),
            missed_high_count=int(((pred <= 75)&high).sum()),
            peak_prediction=float(pred[at_peak]), peak_observed=float(y[at_peak]),
        )
        discrepancies = [abs(float(getattr(row, key))-value) for key, value in values.items()]
        largest = float(max(discrepancies))
        if largest > 1e-9 or pd.Timestamp(row.peak_date) != frame.date.iloc[at_peak]:
            raise ValueError(f"Saved prediction/metric mismatch: {row.fold}/{row.seed}/{row.arm}")
        frames[row.fold, int(row.seed), row.arm] = frame
        audit.append(dict(fold=row.fold, seed=int(row.seed), arm=row.arm,
                          n=len(y), maximum_metric_error=largest,
                          last_date=str(frame.date.max().date()), metric_verified=True))
    # Observations and histories must be identical across all arms and seeds of
    # each period; the report never pools different truth vectors.
    for fold in FOLDS:
        available = [frame for (name, _, _), frame in frames.items() if name == fold]
        if not available:
            raise ValueError(f"No completed real baseline for {fold}")
        reference = available[0]
        for frame in available[1:]:
            pd.testing.assert_series_equal(frame.date, reference.date, check_names=False)
            np.testing.assert_array_equal(frame.observed_pm25, reference.observed_pm25)
            np.testing.assert_array_equal(frame.observed_lag1, reference.observed_lag1)
    return frames, pd.DataFrame(audit)


def summaries(metrics):
    numeric = [key for key in metrics.columns if pd.api.types.is_numeric_dtype(metrics[key])
               and key not in {"seed", "selected_bank"}]
    records = []
    for fold in FOLDS:
        for arm in ARMS:
            group = metrics.loc[metrics.fold.eq(fold)&metrics.arm.eq(arm)]
            row = dict(fold=fold, arm=arm, n_expected=len(SEEDS), n_available=len(group),
                       available_seeds=",".join(map(str, sorted(group.seed.astype(int)))),
                       missing_seeds=",".join(map(str, sorted(set(SEEDS)-set(group.seed.astype(int))))),
                       complete_all_seeds=len(group) == len(SEEDS),
                       uncertainty="SD across seeds on one fixed period; not independent data replicates")
            for key in numeric:
                row[key+"_mean"] = float(group[key].mean()) if len(group) else np.nan
                row[key+"_sd"] = float(group[key].std(ddof=1)) if len(group) > 1 else np.nan
            records.append(row)
    return pd.DataFrame(records), numeric


def contrasts(metrics, numeric):
    indexed = metrics.set_index(["fold", "seed", "arm"])
    rows = []
    for name, target, reference in CONTRASTS:
        for fold in FOLDS:
            for seed in SEEDS:
                target_key, reference_key = (fold, seed, target), (fold, seed, reference)
                have_target, have_reference = target_key in indexed.index, reference_key in indexed.index
                complete = have_target and have_reference
                row = dict(contrast=name, fold=fold, seed=seed, target_arm=target,
                           reference_arm=reference, target_available=have_target,
                           reference_available=have_reference, complete_pair=complete)
                for key in numeric:
                    a = float(indexed.loc[target_key, key]) if have_target else np.nan
                    b = float(indexed.loc[reference_key, key]) if have_reference else np.nan
                    row["target_"+key], row["reference_"+key] = a, b
                    row["difference_"+key] = a-b if complete else np.nan
                    if key.startswith("rmse_") or key in ("mae",):
                        row["percent_"+key] = 100.*(a-b)/b if complete and b != 0 else np.nan
                rows.append(row)
    per_seed = pd.DataFrame(rows)
    difference_columns = [key for key in per_seed if key.startswith(("difference_", "percent_"))]
    aggregates = []
    for name, _, _ in CONTRASTS:
        for fold in FOLDS:
            group = per_seed.loc[per_seed.contrast.eq(name)&per_seed.fold.eq(fold)]
            paired = group.loc[group.complete_pair]
            row = dict(contrast=name, fold=fold, n_expected=len(SEEDS), n_complete_pairs=len(paired),
                       missing_pair_seeds=",".join(map(str, group.loc[~group.complete_pair, "seed"])),
                       all_three_RMSE_nonincreasing_seed_count=int((paired[[
                           "difference_rmse_all", "difference_rmse_high", "difference_rmse_clean"]] <= 1e-10).all(axis=1).sum()),
                       high_improved_without_all_or_clean_increase_seed_count=int((
                           (paired.difference_rmse_high < -1e-10)&
                           (paired.difference_rmse_all <= 1e-10)&
                           (paired.difference_rmse_clean <= 1e-10)).sum()))
            for key in difference_columns:
                row[key+"_mean"] = float(paired[key].mean()) if len(paired) else np.nan
                row[key+"_sd"] = float(paired[key].std(ddof=1)) if len(paired) > 1 else np.nan
            aggregates.append(row)
    return per_seed, pd.DataFrame(aggregates)


def style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"], "font.size": 7.5,
        "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.linewidth": .65, "lines.linewidth": 1.,
        "xtick.major.width": .6, "ytick.major.width": .6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.direction": "in", "ytick.direction": "in", "mathtext.fontset": "stix",
        "legend.frameon": False, "svg.fonttype": "path", "axes.unicode_minus": True,
        "text.parse_math": False,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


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


def figures(report, frames, summary, metrics):
    style()
    folder = report/"figures"
    folder.mkdir(parents=True, exist_ok=True)
    mm = 1/25.4
    files = []
    # Three error panels use separate labelled scales and a common arm legend.
    fig, axes = plt.subplots(1, 3, figsize=(178*mm, 73*mm))
    fig.subplots_adjust(left=.07, right=.988, bottom=.18, top=.80, wspace=.32)
    width = .17
    for panel, (ax, metric, label) in enumerate(zip(
            axes, ("rmse_all", "rmse_high", "rmse_clean"), ("整体", "高值", "普通日"))):
        relevant = summary[metric+"_mean"].dropna()
        maxima = (summary[metric+"_mean"]+summary[metric+"_sd"].fillna(0)).dropna()
        ymax = max(1., float(maxima.max())*1.18) if len(relevant) else 1.
        for arm_index, arm in enumerate(ARMS):
            for fold_index, fold in enumerate(FOLDS):
                row = summary.loc[summary.fold.eq(fold)&summary.arm.eq(arm)].iloc[0]
                x = fold_index+(arm_index-1.5)*width
                if int(row.n_available):
                    ax.bar(x, row[metric+"_mean"], width=width*.87, color=COLORS[arm],
                           edgecolor="white", linewidth=.3, zorder=2)
                    sd = row[metric+"_sd"]
                    if pd.notna(sd):
                        ax.errorbar(x, row[metric+"_mean"], yerr=sd, color="black",
                                    elinewidth=.6, capsize=1.6, capthick=.6, zorder=3)
                else:
                    ax.text(x, ymax*.035, "未完成", rotation=90, ha="center", va="bottom",
                            color=COLORS[arm], fontproperties=cjk_font(5.5))
        ax.set_xticks(range(len(FOLDS)), [FOLD_LABEL[x] for x in FOLDS], fontproperties=cjk_font())
        ax.set_ylim(0, ymax)
        ax.set_title(f"({chr(97+panel)}) {label}", loc="left", pad=7, fontproperties=cjk_font(8))
        ax.set_ylabel("RMSE / (μg·m⁻³)")
        axes_style(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[arm], label=ARM_LABEL[arm]) for arm in ARMS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.52, .99), ncol=4,
               handlelength=1.1, columnspacing=1.6, prop=cjk_font(7))
    files += save_figure(fig, folder, "Fig01_三期四臂整体高值普通日误差")

    # The seed and period were fixed before reading this round's predictions.
    main42 = {arm: frames.get(("main", 42, arm)) for arm in ARMS}
    maximum = max(float(frame[["observed_pm25", "predicted_pm25"]].max().max())
                  for frame in main42.values() if frame is not None)
    upper = max(250., np.ceil(maximum/50.)*50.)
    fig, axes = plt.subplots(2, 2, figsize=(164*mm, 164*mm), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.975, bottom=.13, top=.95, wspace=.20, hspace=.24)
    for index, (ax, arm) in enumerate(zip(axes.flat, ARMS)):
        ax.plot([0, upper], [0, upper], color="black", ls=(0, (4, 3)), lw=.85, zorder=1)
        frame = main42[arm]
        if frame is None:
            ax.text(.5, .5, "未完成", transform=ax.transAxes, ha="center", va="center",
                    color="#777777", fontproperties=cjk_font())
        else:
            high = frame.observed_pm25 > 75
            ax.scatter(frame.loc[~high, "observed_pm25"], frame.loc[~high, "predicted_pm25"],
                       s=8, color="#AAAAAA", edgecolors="none", alpha=.65, zorder=2)
            ax.scatter(frame.loc[high, "observed_pm25"], frame.loc[high, "predicted_pm25"],
                       s=20, facecolors="none", edgecolors="black", linewidths=.75, zorder=3)
            row = metrics.loc[metrics.fold.eq("main")&metrics.seed.eq(42)&metrics.arm.eq(arm)].iloc[0]
            ax.text(.045, .955, "R² = "+fmt(row.r2, 3)+"\nRMSE = "+fmt(row.rmse_all)+
                    "\n高值 RMSE = "+fmt(row.rmse_high), transform=ax.transAxes,
                    ha="left", va="top", fontproperties=cjk_font(), linespacing=1.3)
        ax.set_xlim(0, upper)
        ax.set_ylim(0, upper)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.arange(0, upper+.1, 50))
        ax.set_yticks(np.arange(0, upper+.1, 50))
        ax.set_title(f"({chr(97+index)}) {ARM_LABEL[arm]}", loc="left", pad=7, fontproperties=cjk_font(8))
        if index >= 2:
            ax.set_xlabel("观测浓度 / (μg·m⁻³)", fontproperties=cjk_font(8))
        if index % 2 == 0:
            ax.set_ylabel("估计浓度 / (μg·m⁻³)", fontproperties=cjk_font(8))
        axes_style(ax)
    legend = [Line2D([], [], marker="o", linestyle="none", ms=3.5, color="#AAAAAA", label="观测值 ≤75"),
              Line2D([], [], marker="o", linestyle="none", ms=4, mfc="none", mec="black", label="观测值 >75"),
              Line2D([], [], color="black", ls=(0, (4, 3)), lw=.85, label="1∶1线")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.54, .015), ncol=3,
               handlelength=2, columnspacing=2, prop=cjk_font(7))
    files += save_figure(fig, folder, "Fig02_主期seed42四臂散点")

    # Retain the predeclared January 5--15 window even when a model's own peak
    # occurs outside it.  Do not recenter or select the best seed.
    reference = main42["R"]
    mask = reference.date.between("2023-01-05", "2023-01-15")
    if int(mask.sum()) != 11:
        raise ValueError("The fixed January 5--15 interval requires exactly 11 saved dates.")
    fig, ax = plt.subplots(figsize=(174*mm, 85*mm))
    fig.subplots_adjust(left=.10, right=.98, bottom=.20, top=.82)
    ax.plot(reference.loc[mask, "date"], reference.loc[mask, "observed_pm25"],
            color="black", marker="o", ms=3, lw=1.3, label="观测", zorder=5)
    line_styles = {"R": ":", "B": "--", "G": "-.", "G_S": "-"}
    marker = {"R": "s", "B": "^", "G": "D", "G_S": "v"}
    figure_data, missing = [], []
    for arm in ARMS:
        frame = main42[arm]
        if frame is None:
            missing.append(arm)
        else:
            interval = frame.loc[frame.date.between("2023-01-05", "2023-01-15")]
            ax.plot(interval.date, interval.predicted_pm25, color=COLORS[arm],
                    ls=line_styles[arm], marker=marker[arm], ms=2.7, lw=1., label=ARM_LABEL[arm], zorder=3)
        for i in np.flatnonzero(mask.to_numpy()):
            figure_data.append(dict(date=str(reference.date.iloc[i].date()), arm=arm, seed=42,
                                    observed_pm25=float(reference.observed_pm25.iloc[i]),
                                    predicted_pm25=np.nan if frame is None else float(frame.predicted_pm25.iloc[i]),
                                    available=frame is not None))
    for arm in missing:
        ax.plot([], [], color=COLORS[arm], ls=line_styles[arm], label=ARM_LABEL[arm]+"（未完成）")
    ax.set_xlim(pd.Timestamp("2023-01-04 18:00"), pd.Timestamp("2023-01-15 06:00"))
    ax.set_ylim(0, max(250., np.ceil(maximum/50.)*50.))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_ylabel("PM₂.₅ / (μg·m⁻³)")
    ax.set_xlabel("日期（2023年）", fontproperties=cjk_font(8))
    ax.legend(loc="lower center", bbox_to_anchor=(.50, 1.03), ncol=3,
              handlelength=2.2, columnspacing=1.6, prop=cjk_font(7))
    axes_style(ax)
    files += save_figure(fig, folder, "Fig03_主期seed42固定Jan05至15过程")
    save_csv(report, "Fig03_固定窗口绘图数据.csv", pd.DataFrame(figure_data))
    return files


def background_context(report):
    if not BACKGROUND.is_file():
        return None
    old = csv(BACKGROUND)
    old = old.loc[old["mode"].eq("delta_q75")&old.fold.isin(FOLDS)].copy()
    old["comparison_scope"] = "38-feature historical background; not this experiment's matched control"
    save_csv(report, "context_38_features_not_matched.csv", old)
    return old


def report_markdown(report, summary, paired, pairs, fits, complete, background, support):
    lines = ["# 固定预测器增强机制对照", "",
             "本轮固定20列同期环境输入和单头HGB，直接估计当日PM₂.₅；真实行权重为1，增强行权重为0.25。"
             "B、G与G+S使用相同增强行数和AP类别配额。G与G+S共享同一无DI/RI训练损失的生成器及预先规定的批次流，"
             "S只增加完整批次的全局DI/RI相关符号验收。", "",
             f"完成 {len(fits)} 次本轮HGB拟合，{int(complete.get('new_GAN_fits', 0))} 次新GAN拟合。"
             f"共9个时期×seed组合，G+S完成 {int(pairs.status.eq('paired').sum())}/9。"
             "候选筛选在全部预测之前冻结；未完成组不补齐、不计为零误差，也不从均值表中隐藏。", ""]
    lookup = summary.set_index(["fold", "arm"])
    if (lookup.loc[("main", "G_S"), "n_available"] == 3 and
            lookup.loc[("historical_2020", "G_S"), "n_available"] == 3):
        main_r = lookup.loc[("main", "R"), "rmse_high_mean"]
        main_g = lookup.loc[("main", "G"), "rmse_high_mean"]
        main_s = lookup.loc[("main", "G_S"), "rmse_high_mean"]
        h20_g = lookup.loc[("historical_2020", "G"), "rmse_high_mean"]
        h20_s = lookup.loc[("historical_2020", "G_S"), "rmse_high_mean"]
        h21_n = int(lookup.loc[("historical_2021", "G_S"), "n_available"])
        lines += [f"**本轮没有建立当前筛选方法的稳定预测收益。** 主期G+S高值RMSE为{fmt(main_s)}，"
                  f"比G的{fmt(main_g)}略低，但仍高于真实数据R的{fmt(main_r)}；"
                  f"2020期则由G的{fmt(h20_g)}上升至G+S的{fmt(h20_s)}，"
                  f"2021期G+S仅完成{h21_n}/3。不能据主期的小幅变化认定S有效，也不能宣称已经解决高值低估。", ""]
    lines += [
             "## 误差", "",
             "高值定义为观测值>75 μg·m⁻³，普通日为≤75；该分组不能直接称为全部重污染日。"
             "下表为各seed分别计算指标后取均值±样本SD，单位μg·m⁻³。", "",
             "|时期|数据臂|完成seed数|整体RMSE|高值RMSE|普通日RMSE|高值偏差|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples(index=False):
        r = pd.Series(row._asdict())
        lines.append(f"|{FOLD_LABEL[row.fold]}|{ARM_LABEL[row.arm]}|{row.n_available}/3|"+
                     "|".join(fmt_mean_sd(r, key) for key in ("rmse_all", "rmse_high", "rmse_clean", "bias_high"))+"|")
    lines += ["", "存在缺失时，均值只描述已完成seed，不能代表全部预定组合；不做跨时期的幸存者汇总来声称整体有效。"
              "SD仅反映固定时期中seed的变化，不能当作独立数据重复或显著性证据。"
              "三个时期来自同一城市，训练前缀嵌套，验证时间亦有重叠，不能合并解释为独立地区验证。", "",
              "## 配对差值", "",
              "差值=前者−后者。RMSE负值表示改善；高值偏差的正负变化须结合原偏差判断，不能一概称为改善。"
              "只汇总双方均完成的同一时期、同一seed配对，并明确缺失数量。", "",
              "|时期|对照|完整配对|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|高值改善且整体/普通日未上升的seed数|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in paired.itertuples(index=False):
        lines.append(f"|{FOLD_LABEL[row.fold]}|{row.contrast}|{row.n_complete_pairs}/3|"
                     f"{fmt(row.difference_rmse_all_mean)}|{fmt(row.difference_rmse_high_mean)}|"
                     f"{fmt(row.difference_rmse_clean_mean)}|"
                     f"{row.high_improved_without_all_or_clean_increase_seed_count}/{row.n_complete_pairs}|")
    lines += ["", "B−R检验重复采样；G−B检验生成是否增加价值；(G+S)−G检验当前事后集合筛选。"
              "若G+S缺失，只能报告固定预算未找到合格批次，不能把其他两组差值当成S的效果。", "",
              "## 生成资格与缺失", "",
              "|时期|seed|状态|G批次|G+S批次|请求行数|G行数|G+S行数|尝试批次数|S与G同批|",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for row in pairs.itertuples(index=False):
        lines.append(f"|{FOLD_LABEL[row.fold]}|{row.seed}|{row.status}|{fmt(row.G_bank, 0)}|"
                     f"{fmt(row.G_S_bank, 0)}|{row.n_requested}|{row.n_G}|{row.n_G_S}|"
                     f"{row.bank_count}|{row.S_same_as_G}|")
    missing = int(pairs.status.ne("paired").sum())
    same = pairs.S_same_as_G.astype(str).str.lower().isin(["true", "1"]).sum()
    lines += ["", f"{missing}/9个组合没有形成完整G/G+S配对；{int(same)}/9个组合的G与G+S为同一批，"
              "后者应如实记录为没有发生额外筛选处理。"
              "最多20批的搜索失败不是对所有可能样本集合不可行的数学证明。"
              "全局相关符号是领域代理先验，不是逐日因果或化学守恒。", "",
              "首次CPU恢复未能通过bank0精确复现的启动尝试已单独归档，且未进行HGB拟合。"
              "本报告只统计正式完成运行，不把该启动失败混入本轮预测均值。", ""]
    if support is not None:
        subset = support.loc[support.fold.eq("main")&support.scope.eq("augmented")&support.arm.isin(("G", "G_S"))]
        lines += ["## 条件覆盖仍未得到真实标签验证", "",
                  "训练诊断将生成端点PM₂.₅与其真实历史context的前日浓度相减，查看高背景（lag>75）且增量>100的组合。"
                  "这是生成输出的条件描述，不是对新事件真实标签的验证。", "",
                  "|主期数据臂|seed|满足组合的生成行数|对应的不同真实context数|", "|---|---:|---:|---:|"]
        for arm in ("G", "G_S"):
            for seed in SEEDS:
                row = subset.loc[subset.arm.eq(arm)&subset.seed.eq(seed)]
                if len(row) != 1:
                    raise ValueError("Expected one saved context-support row per available main arm/seed.")
                row = row.iloc[0]
                lines.append(f"|{ARM_LABEL[arm]}|{seed}|{int(row.n_lag_gt75_delta_gt100)}|"
                             f"{int(row.unique_contexts_lag_gt75_delta_gt100)}|")
        lines += ["", "G的三组生成行数为2/4/2，G+S为1/2/2；每组均只依附1个真实context。"
                  "同一历史context上的多个随机输出不是新增独立污染事件。"
                  "生成浓度与继承历史的标签相容性尚未证实，不能称作已经填补真实条件支持。"
                  "本轮预测器只有20列同期环境输入，也未将该历史context作为预测特征。", ""]
    if background is not None:
        old_label = {"real_only": "真实数据", "bootstrap": "重采样", "parent_epoch100": "既有约束GAN"}
        lines += ["## 已有38列流程背景（非本轮匹配对照）", "",
                  "以下为先前保存的delta_q75流程。它包含PM历史、过程特征和多个组合组件，"
                  "不能用于本轮GAN或S的单因素归因。20列机制对照即使局部改善，也不能据此宣称超过已有38列强流程。", "",
                  "|时期|旧数据臂|整体RMSE|高值RMSE|普通日RMSE|", "|---|---|---:|---:|---:|"]
        for row in background.itertuples(index=False):
            lines.append(f"|{FOLD_LABEL[row.fold]}|{old_label.get(row.arm, row.arm)}|"
                         f"{fmt(row.rmse_all_mean)}|{fmt(row.rmse_high_mean)}|{fmt(row.rmse_clean_mean)}|")
        lines += ["", "旧真实数据流程的3个展示seed位置来自1次实际拟合，不是3次独立训练。", ""]
    lines += ["## 图与解释边界", "",
              "- 图1：三个时期四个数据臂的整体、高值、普通日RMSE；误差线为seed间样本SD，缺失处标记未完成。",
              "- 图2：主期固定seed42，四臂共用轴限与1∶1线；高值为空心点。没有选择最佳seed，未完成臂保留空面板。",
              "- 图3：主期固定seed42、2023年1月5—15日。窗口不按本轮预测最高值重设；全期峰值日期仍保留在指标CSV。", "",
              "本轮是对已反复查看时期的探索性机制检验，不是新增盲测；没有读取2023年9月后的本地原始数值。"
              "上游最终数据的CTGAN插补独立性仍不能由本轮证明。没有自动采用任何方法。", "",
              "完整逐seed指标、全部缺失配对、均值SD和生成成本见同目录CSV；原始预测和生成资格记录保留在实验目录。", ""]
    (report/"完整结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    complete = js(out/"run_complete.json")
    if not complete.get("completed") or complete.get("max_local_numeric_date") != "2023-08-31":
        raise ValueError("Reporting requires the completed frozen experiment.")
    metrics, pairs, fits = (csv(out/name) for name in
                            ("validation_metrics.csv", "generation_pairs.csv", "model_fit_counts.csv"))
    if (metrics.duplicated(["fold", "seed", "arm"]).any() or
            pairs.duplicated(["fold", "seed"]).any() or
            len(pairs) != 9 or len(metrics) != len(fits) or
            not set(metrics.fold).issubset(FOLDS) or not set(metrics.arm).issubset(ARMS) or
            not set(metrics.seed.astype(int)).issubset(SEEDS)):
        raise ValueError("Unexpected or duplicate completed-run keys.")
    if len(fits) != int(fits.actual_new_fits.sum()) or len(fits) != complete["new_HGB_fits"]:
        raise ValueError("Fit accounting differs from the completion receipt.")
    frames, metric_audit = recompute_predictions(out, metrics)
    for row in pairs.itertuples(index=False):
        for arm, count in (("G", row.n_G), ("G_S", row.n_G_S)):
            have_prediction = (row.fold, int(row.seed), arm) in frames
            if have_prediction != (int(count) > 0):
                raise ValueError("Missing qualification arms and prediction inventory disagree.")
    report = out/"report"
    report.mkdir(parents=True, exist_ok=True)
    summary, numeric = summaries(metrics)
    per_seed, paired = contrasts(metrics, numeric)
    save_csv(report, "validation_per_seed.csv", metrics)
    save_csv(report, "group_mean_sd.csv", summary)
    save_csv(report, "matched_contrasts_per_seed.csv", per_seed)
    save_csv(report, "matched_contrasts_mean_sd.csv", paired)
    for name, _, _ in CONTRASTS:
        save_csv(report, name.replace("-", "_minus_")+"_per_seed.csv", per_seed.loc[per_seed.contrast.eq(name)])
        save_csv(report, name.replace("-", "_minus_")+"_mean_sd.csv", paired.loc[paired.contrast.eq(name)])
    save_csv(report, "generation_pairs_with_failures.csv", pairs)
    save_csv(report, "prediction_metric_recomputation.csv", metric_audit)
    background = background_context(report)
    support_path = out/"training_context_support.csv"
    support = csv(support_path) if support_path.is_file() else None
    if support is not None:
        save_csv(report, "training_context_support.csv", support)
    artifacts = figures(report, frames, summary, metrics)
    report_markdown(report, summary, paired, pairs, fits, complete, background, support)
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise RuntimeError(f"A saved source changed while reporting: {path}")
    outputs = {str(path): sha(path) for path in report.rglob("*")
               if path.is_file() and path.name != "report_integrity_audit.json"}
    receipt = dict(
        verified=True, new_fits=0, GAN_forward_calls=0, models_loaded=0,
        raw_spreadsheets_read=0, new_raw_numeric_data_read=False,
        input_files_unchanged=len(HASHES), input_sha256=HASHES,
        prediction_files_checked=len(frames), metric_rows=len(metrics),
        maximum_metric_recomputation_error=float(metric_audit.maximum_metric_error.max()),
        summary_rows=len(summary), expected_summary_rows=12,
        matched_contrast_rows=len(per_seed), expected_contrast_rows=27,
        missing_G_S_bundles=int(pairs.status.ne("paired").sum()),
        fixed_scatter_seed=42, fixed_process_seed=42,
        fixed_process_window=["2023-01-05", "2023-01-15"],
        no_best_seed_or_interval_selection=True, figure_paths=artifacts,
        seed_SD_is_not_independent_data_uncertainty=True,
        background_38_features_is_not_matched_control=background is not None,
        output_sha256=outputs,
    )
    write_json(report/"report_integrity_audit.json", receipt)
    print(json.dumps({key: receipt[key] for key in (
        "verified", "prediction_files_checked", "maximum_metric_recomputation_error",
        "missing_G_S_bundles", "new_fits", "GAN_forward_calls")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
