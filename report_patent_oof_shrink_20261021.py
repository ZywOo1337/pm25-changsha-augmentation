"""Visualize the frozen OOF residual-shrink experiment without fitting models.

Run only after completion.json has been written by the experiment runner.
All displayed metrics are recomputed from the common evaluated dates.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "outputs/patent_oof_residual_shrink_20261021"
OUT = SRC / "report"
SEEDS = [42, 2026, 3407]
ARMS = [
    "Nmean", "R22_raw", "R22_oof", "G_phys_raw", "G_phys_oof",
    "G_no_cov_raw", "G_no_cov_oof", "D_phys_raw", "D_phys_oof",
]
LABELS = [
    "邻城均值",
    "未扩充 · 原修正", "未扩充 · OOF收缩",
    "物化GAN · 原修正", "物化GAN · OOF收缩",
    "关闭DI/RI损失GAN · 原修正", "关闭DI/RI损失GAN · OOF收缩",
    "真实重复 · 原修正", "真实重复 · OOF收缩",
]
BLACK, GREY, ORANGE, BLUE, RED = "#252525", "#a5a9ad", "#b27841", "#246b90", "#a23f38"
SEED_COLORS = ["#174d70", "#287fa4", "#6b9ab4"]
SEED_STYLES = ["-", "--", ":"]
UNIT = "μg·m⁻³"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 10.5, "axes.titlesize": 11.5, "axes.labelsize": 10.5,
        "axes.unicode_minus": False, "axes.linewidth": .8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
        "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def clean(ax):
    ax.spines[["right", "top"]].set_visible(False)


def foot(fig, text, y=.023):
    fig.text(.5, y, text, ha="center", va="bottom", fontsize=9, color="#454545")


def parse_bool(series):
    if series.dtype == bool:
        return series
    values = series.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False})
    if values.isna().any():
        raise ValueError("Unrecognized evaluable values")
    return values.astype(bool)


def main():
    if not (SRC / "completion.json").is_file():
        raise RuntimeError("Training/evaluation is not complete: completion.json is absent.")
    names = [
        "completion.json", "predictions_full_calendar.csv", "pooled_metrics.csv",
        "mean_seed_metrics.csv", "fold_metrics.csv", "event_metrics.csv", "alphas.json",
    ]
    hashes = {str(SRC / name): sha(SRC / name) for name in names if (SRC / name).is_file()}
    pred = pd.read_csv(SRC / "predictions_full_calendar.csv", dtype={"fold": str}, float_precision="round_trip")
    pred["date"] = pd.to_datetime(pred["date"])
    pred["evaluable"] = parse_bool(pred.evaluable)
    assert pred.date.max() <= pd.Timestamp("2021-02-21")
    assert set(pred.arm) == set(ARMS) and set(pred.seed) == set(SEEDS)
    assert not pred.duplicated(["fold", "seed", "arm", "date"]).any()
    reference = pred[(pred.arm == "Nmean") & (pred.seed == 42)].sort_values("date").reset_index(drop=True)
    assert len(reference) == 1089 and reference.evaluable.sum() == 1020
    assert int((reference.loc[reference.evaluable, "reference_pm25"] > 75).sum()) == 117
    saved = pd.read_csv(SRC / "pooled_metrics.csv", float_precision="round_trip")
    checked = []
    for (arm, seed), group in pred.groupby(["arm", "seed"]):
        g = group.sort_values("date").reset_index(drop=True)
        assert len(g) == len(reference)
        assert g.date.equals(reference.date) and g.fold.equals(reference.fold)
        assert g.evaluable.equals(reference.evaluable)
        np.testing.assert_allclose(g.reference_pm25, reference.reference_pm25, equal_nan=True)
        a = g[g.evaluable]
        y, yh = a.reference_pm25.to_numpy(), a.predicted_pm25.to_numpy()
        assert np.isfinite(y).all() and np.isfinite(yh).all()
        error, high = yh-y, y > 75
        row = {
            "arm": arm, "seed": int(seed), "n": len(a), "n_high": int(high.sum()),
            "rmse_all": float(np.sqrt(np.mean(error**2))),
            "rmse_high": float(np.sqrt(np.mean(error[high]**2))),
            "rmse_clean": float(np.sqrt(np.mean(error[~high]**2))),
            "r2": float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
            "bias_high": float(error[high].mean()),
        }
        saved_row = saved[(saved.arm == arm) & (saved.seed == seed)]
        assert len(saved_row) == 1
        for key in ["rmse_all", "rmse_high", "rmse_clean"]:
            assert abs(row[key]-float(saved_row.iloc[0][key])) < 1e-9
        checked.append(row)
    checked = pd.DataFrame(checked)
    means = checked.groupby("arm").mean(numeric_only=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    checked.to_csv(OUT / "data/重新计算的逐seed指标.csv", index=False, encoding="utf-8-sig")
    means.loc[ARMS].to_csv(OUT / "data/三seed均值指标.csv", encoding="utf-8-sig")
    pred.to_csv(OUT / "data/图示完整日历.csv", index=False, encoding="utf-8-sig")
    style()
    figures = []
    with PdfPages(OUT / "OOF残差收缩_完整图册.pdf") as combined:
        def save(fig, stem):
            fig.canvas.draw()
            for ext in ["png", "pdf", "svg"]:
                fig.savefig(OUT / f"{stem}.{ext}")
            combined.savefig(fig)
            figures.append(stem)
            plt.close(fig)

        # Every prespecified arm and seed; the seed range is not a confidence interval.
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 5.8), sharey=True)
        keys = ["rmse_all", "rmse_high", "rmse_clean"]
        titles = ["(a) 整体 · 1020日", "(b) 高值日 · 117日", "(c) 普通日 · 903日"]
        for ax, key, title in zip(axes, keys, titles):
            table = checked.pivot(index="arm", columns="seed", values=key).loc[ARMS, SEEDS]
            low, high = table.to_numpy().min(), table.to_numpy().max()
            span = max(high-low, .1)
            ax.set_xlim(low-.12*span, high+.48*span)
            for i, arm in enumerate(ARMS):
                color = BLACK if arm == "Nmean" else BLUE if arm.endswith("oof") else ORANGE
                vals = table.loc[arm].to_numpy()
                ax.hlines(i, vals.min(), vals.max(), color=color, lw=1.4)
                ax.scatter(vals, i+np.array([-.09, 0, .09]), s=13, color=color, alpha=.6, zorder=3)
                ax.scatter(vals.mean(), i, s=37, color=color, edgecolors="white", lw=.6, zorder=4)
                ax.text(.99, i, f"{vals.mean():.3f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=9.5, color=color)
            for y in [.5, 2.5, 4.5, 6.5]:
                ax.axhline(y, color="#dddddd", lw=.5)
            ax.axvline(means.loc["Nmean", key], color="#999999", ls=":", lw=.8)
            ax.set_title(title, loc="left", pad=10)
            ax.set_xlabel(f"RMSE / ({UNIT})")
            ax.set_yticks(range(len(ARMS)))
            ax.set_ylim(len(ARMS)-.55, -.55)
            ax.tick_params(axis="y", length=0, pad=8)
            clean(ax)
        axes[0].set_yticklabels(LABELS, fontsize=10)
        handles = [Line2D([], [], color=c, marker="o", lw=1, label=l) for c,l in [
            (BLACK, "邻城均值"), (ORANGE, "原局地修正"), (BLUE, "训练期OOF收缩")]]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.62, .065), ncol=3,
                   frameon=False, fontsize=10)
        foot(fig, "点与数字：三seed均值；横线：seed范围。虚线：邻城均值。高值：参考值 >75 μg·m⁻³。")
        fig.subplots_adjust(left=.265, right=.985, top=.91, bottom=.20, wspace=.23)
        save(fig, "01_九组方案误差")

        def matrix(arm, dates):
            return pred[pred.arm == arm].pivot(index="date", columns="seed", values="predicted_pm25").reindex(dates)[SEEDS]

        def draw_series(ax, ref, individual=False):
            dates = ref.date.to_numpy()
            valid = ref.evaluable.to_numpy()
            for day in ref.loc[~ref.evaluable, "date"]:
                ax.axvspan(day-pd.Timedelta(hours=12), day+pd.Timedelta(hours=12), color="#ededed", lw=0, zorder=0)
            y = ref.reference_pm25.to_numpy(copy=True)
            # The common evaluation cohort controls both reference and predictions.
            y[~valid] = np.nan
            ax.plot(dates, y, color=BLACK, lw=1.25, marker="o" if individual else None,
                    ms=3, label="档案日均参考", zorder=6)
            for arm, color, label, ls in [
                ("Nmean", GREY, "邻城均值", "--"),
                ("G_phys_raw", ORANGE, "原物化GAN · 三seed均值", "-"),
            ]:
                a = matrix(arm, ref.date)
                avg = a.mean(axis=1, skipna=False).to_numpy()
                avg[~valid] = np.nan
                ax.plot(dates, avg, color=color, ls=ls, lw=1.05, label=label, zorder=3)
            a = matrix("G_phys_oof", ref.date)
            if individual:
                for seed, color, ls in zip(SEEDS, SEED_COLORS, SEED_STYLES):
                    y = a[seed].to_numpy(copy=True)
                    y[~valid] = np.nan
                    ax.plot(dates, y, color=color, ls=ls, lw=1.05, label=f"OOF物化GAN · seed {seed}", zorder=4)
            else:
                avg = a.mean(axis=1, skipna=False).to_numpy()
                lo, hi = a.min(axis=1).to_numpy(), a.max(axis=1).to_numpy()
                avg[~valid] = np.nan
                lo[~valid] = np.nan
                hi[~valid] = np.nan
                ax.plot(dates, avg, color=BLUE, lw=1.1, label="OOF物化GAN · 三seed均值", zorder=4)
                ax.fill_between(dates, lo, hi, color=BLUE, alpha=.16, lw=0, zorder=2)
            ax.set_ylabel(f"PM₂.₅ / ({UNIT})")
            clean(ax)

        # All three full calendars; no favorable event selection or curve shifts.
        fig, axes = plt.subplots(3, 1, figsize=(11.8, 7.7))
        for i, fold in enumerate(["2018", "2019", "2020"]):
            ax = axes[i]
            ref = reference[reference.fold == fold]
            draw_series(ax, ref)
            ax.set_title(f"({chr(97+i)}) {ref.date.min():%Y-%m-%d}—{ref.date.max():%Y-%m-%d}"
                         f"   可评价 {int(ref.evaluable.sum())}/{len(ref)} 日", loc="left", fontsize=11, pad=7)
            ax.set_xlim(ref.date.min(), ref.date.max())
            ax.set_ylim(0, 305)
            ax.set_yticks([0, 75, 150, 225, 300])
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        handles, labels = axes[0].get_legend_handles_labels()
        handles += [Patch(facecolor=BLUE, alpha=.16), Patch(facecolor="#ededed")]
        labels += ["OOF三seed范围", "不可评价日期"]
        fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False,
                   bbox_to_anchor=(.54, .995), fontsize=9.5)
        foot(fig, "完整日历，缺档断线；阴影为seed范围。均值曲线未标注逐seed平均RMSE。")
        fig.subplots_adjust(left=.08, right=.985, top=.88, bottom=.08, hspace=.43)
        save(fig, "02_三个历史时段完整曲线")

        # Original three dates plus the two previously identified rank-flip dates.
        cases = ["2018-12-01", "2019-09-21", "2021-01-05", "2020-12-28", "2021-01-28"]
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.3))
        for i, date in enumerate(cases):
            ax = axes.flat[i]
            centre = pd.Timestamp(date)
            ref = reference[reference.date.between(centre-pd.Timedelta(days=5), centre+pd.Timedelta(days=5))]
            draw_series(ax, ref, individual=True)
            ax.axvline(centre, color="#aaaaaa", ls=":", lw=.7, zorder=1)
            ax.set_title(f"({chr(97+i)}) {date}", loc="left", pad=8)
            ax.set_xlim(ref.date.min()-pd.Timedelta(hours=7), ref.date.max()+pd.Timedelta(hours=7))
            ax.set_ylim(0, 305 if i < 3 else 180)
            ax.set_yticks([0, 75, 150, 225, 300] if i < 3 else [0, 60, 120, 180])
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            ax.set_xlabel("日期（月—日）")
            if date == "2019-09-21":
                current = ref[ref.date == centre].iloc[0]
                assert not bool(current.evaluable) and pd.isna(current.reference_pm25)
                ax.plot([centre], [196.0421584685], "x", color=RED, ms=7, mew=1.4, zorder=7)
                ax.annotate("原表196.04\n来源未明；当日缺档", xy=(centre, 196.0421584685),
                            xytext=(.08, .92), textcoords="axes fraction", ha="left", va="top",
                            color=RED, fontsize=9.5,
                            arrowprops={"arrowstyle": "-", "color": RED, "lw": .6})
        axes.flat[5].axis("off")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        handles += [Patch(facecolor="#ededed")]
        labels += ["不可评价日期"]
        axes.flat[5].legend(handles, labels, loc="center left", frameon=False, fontsize=10,
                            handlelength=3, labelspacing=1.15)
        foot(fig, "固定五个案例；新方法全部seed均显示。前三图与后两图纵轴范围不同。原表缺档峰未替换。")
        fig.subplots_adjust(left=.075, right=.985, top=.94, bottom=.10, hspace=.42, wspace=.32)
        save(fig, "03_固定五个峰值案例")

        # A single common baseline and all new GAN seeds avoid duplicate panels.
        fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.9), sharex=True, sharey=True)
        panels = [("Nmean", 42, "邻城均值")] + [("G_phys_oof", s, f"OOF物化GAN · seed {s}") for s in SEEDS]
        for i, (ax, (arm, seed, name)) in enumerate(zip(axes, panels)):
            a = pred[(pred.arm == arm) & (pred.seed == seed) & pred.evaluable]
            high = a.reference_pm25 > 75
            ax.plot([0, 300], [0, 300], color=BLACK, ls="--", lw=.8, zorder=1)
            ax.scatter(a.loc[~high, "reference_pm25"], a.loc[~high, "predicted_pm25"],
                       color=GREY, alpha=.38, s=8, linewidths=0, zorder=2)
            ax.scatter(a.loc[high, "reference_pm25"], a.loc[high, "predicted_pm25"],
                       facecolors="none", edgecolors=BLACK if arm == "Nmean" else BLUE,
                       s=21, lw=.7, zorder=3)
            row = checked[(checked.arm == arm) & (checked.seed == seed)].iloc[0]
            ax.text(.05, .95, f"$R^2$ = {row.r2:.3f}\nRMSE = {row.rmse_all:.3f}\n高值RMSE = {row.rmse_high:.3f}",
                    transform=ax.transAxes, va="top", fontsize=9)
            ax.set_xlim(0, 300)
            ax.set_ylim(0, 300)
            ax.set_xticks([0, 75, 150, 225, 300])
            ax.set_yticks([0, 75, 150, 225, 300])
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"({chr(97+i)}) {name}", loc="left", fontsize=10, pad=9)
            ax.set_xlabel(f"档案日均参考 / ({UNIT})", fontsize=10)
            if i == 0:
                ax.set_ylabel(f"估计浓度 / ({UNIT})", fontsize=10)
            clean(ax)
        foot(fig, "各面板：1020个共同日期；空心点为117个高值日。邻城均值仅展示一次。", y=.035)
        fig.subplots_adjust(left=.055, right=.985, top=.89, bottom=.21, wspace=.18)
        save(fig, "04_共同基线与新GAN散点")

        # Display the timing/detection trade-off alongside amplitude error changes.
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.25))
        ax = axes[0]
        changes = [100*(means.loc["G_phys_oof", k]/means.loc["G_phys_raw", k]-1) for k in keys]
        colors = [BLUE if v < 0 else ORANGE for v in changes]
        ax.bar(range(3), changes, color=colors, width=.55)
        ax.axhline(0, color="#999999", lw=.7)
        for x, value, color in zip(range(3), changes, colors):
            ax.text(x, value+(.22 if value >= 0 else -.22), f"{value:+.2f}%",
                    ha="center", va="bottom" if value >= 0 else "top", color=color, fontsize=10)
        ax.set_xticks(range(3), ["整体", "高值日", "普通日"])
        ax.set_ylabel("RMSE变化 / %")
        ax.set_ylim(min(changes)-1.5, max(1.4, max(changes)+1.1))
        ax.set_title("(a) 幅度误差变化", loc="left", pad=11)
        clean(ax)

        ax = axes[1]
        series = saved[saved.arm.isin(["G_phys_raw", "G_phys_oof"])]
        for i, (key, label) in enumerate([("n_missed_events", "漏报"), ("n_false_predicted_events", "误报")]):
            for dx, arm, color in [(-.16, "G_phys_raw", ORANGE), (.16, "G_phys_oof", BLUE)]:
                vals = series[series.arm == arm].set_index("seed").loc[SEEDS, key].to_numpy(dtype=float)
                ax.vlines(i+dx, vals.min(), vals.max(), color=color, lw=1.4)
                ax.scatter(i+dx+np.array([-.035, 0, .035]), vals, color=color, s=16, alpha=.5)
                ax.scatter(i+dx, vals.mean(), color=color, s=35, zorder=4)
                ax.text(i+dx, vals.max()+.35, f"{vals.mean():.2f}", color=color, ha="center", fontsize=10)
        ax.set_xticks([0, 1], ["漏报", "误报"])
        ax.set_xlim(-.5, 1.5)
        ax.set_ylim(0, float(series[["n_missed_events", "n_false_predicted_events"]].max().max())+1.7)
        ax.set_ylabel("污染片段数")
        ax.set_title("(b) 过程识别", loc="left", pad=11)
        clean(ax)

        ax = axes[2]
        for i, seed in enumerate(SEEDS):
            old = float(series[(series.arm == "G_phys_raw") & (series.seed == seed)].iloc[0].matched_peak_time_mae)
            new = float(series[(series.arm == "G_phys_oof") & (series.seed == seed)].iloc[0].matched_peak_time_mae)
            ax.plot([i-.15, i+.15], [old, new], color="#bcbcbc", lw=.9)
            ax.scatter(i-.15, old, color=ORANGE, s=30, zorder=3)
            ax.scatter(i+.15, new, color=BLUE, s=32, zorder=3)
            ax.text(i-.15, old-.012, f"{old:.3f}", color=ORANGE, ha="center", va="top", fontsize=9)
            ax.text(i+.15, new+.010, f"{new:.3f}", color=BLUE, ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(3), [str(s) for s in SEEDS])
        ax.set_xlabel("随机种子")
        ax.set_ylabel("匹配峰时MAE / 天")
        ax.set_ylim(0, max(.265, float(series.matched_peak_time_mae.max())+.05))
        ax.set_xlim(-.5, 2.5)
        ax.set_title("(c) 峰值时间误差", loc="left", pad=11)
        clean(ax)
        handles = [Line2D([], [], color=c, marker="o", ls="", label=l) for c,l in [
            (ORANGE, "原物化GAN"), (BLUE, "OOF收缩物化GAN")]]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.70, .99), ncol=2,
                   frameon=False, fontsize=10)
        foot(fig, "左：相对原方法的三seed均值变化。中：三seed均值与范围。右：仅统计已匹配片段，须结合漏报解读。")
        fig.subplots_adjust(left=.075, right=.98, top=.80, bottom=.21, wspace=.43)
        save(fig, "05_误差收益与过程代价")

    assert all(sha(path) == digest for path, digest in hashes.items())
    manifest = {
        "source_hashes": hashes, "figures": figures,
        "calendar_days": 1089, "evaluable_days": 1020, "high_days": 117,
        "date_cap": "2021-02-21", "seeds": SEEDS, "arms": ARMS,
        "saved_rmse_recalculation_matches": True, "same_evaluation_cohort_verified": True,
        "source_files_unchanged": True, "new_training_runs_in_this_script": 0,
        "shifted_curves": False, "imputed_references": 0,
        "visual_review_complete": False,
    }
    (OUT / "figure_verification.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "图示说明.txt").write_text(
        "长沙当天PM2.5估计；档案重建日均参考，不是原CTGAN表的直接同口径复现。\n"
        "原修正与OOF收缩使用同一批已保存模型/生成集合；三seed指标逐seed合并三折后计算。\n"
        "完整时序展示三seed均值与范围；固定峰值展示全部三个新方法seed，不选有利seed。\n"
        "1020个共同可评价日期，117个高值日；69个日期不可评价。缺档断线，未填补参考。\n"
        "历史年份已多次用于开发，属于探索性评价；本绘图脚本未读取外层测试。\n"
        "2019-09-21原表196.04来源未明，档案日均缺失，不能据此宣布该峰已解决。\n"
        "关闭DI/RI损失GAN仍保留其他边界和验收条件，不等于完全无约束生成。\n",
        encoding="utf-8")
    print(json.dumps({"output": str(OUT), "figures": figures, "metric_recomputation_matches": True}, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
