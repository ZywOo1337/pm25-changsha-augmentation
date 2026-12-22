"""Figures from frozen predictions; no fitting, date shifts, or target filling."""
from pathlib import Path
import hashlib
import json
import sys
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "outputs/patent_aligned_reference_20261021/allocation_repair"
OUT = ROOT / "reports/current_results_visuals_20261021"
SEEDS = [42, 2026, 3407]
BLUE, ORANGE, BLACK, GREY = "#236b8e", "#b2743a", "#272727", "#a9adb1"
RED, TEAL, PURPLE = "#a5463d", "#43877d", "#786383"
UNIT = "μg·m⁻³"
ARMS = [
    "R22", "G_no_cov_slot", "G_phys_slot", "G_no_cov_pool",
    "G_phys_pool", "D_no_cov_pool", "D_phys_pool",
]
LABELS = [
    "未扩充",
    "GAN · 关闭DI/RI损失 · 原分配",
    "GAN · 开启DI/RI损失 · 原分配",
    "GAN · 关闭DI/RI损失 · 配额修复",
    "GAN · 开启DI/RI损失 · 配额修复",
    "真实重复 · 对应关闭组",
    "真实重复 · 对应开启组",
]
COLORS = [BLACK, "#c4ad93", "#7ba5b8", ORANGE, BLUE, "#9c8fa2", PURPLE]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(name):
    return pd.read_csv(SRC / name, dtype={"fold": str}, float_precision="round_trip")


def load(name):
    return json.loads((SRC / name).read_text(encoding="utf-8"))


def style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.unicode_minus": False, "axes.linewidth": .8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path", "savefig.dpi": 300,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def clean(ax, grid=False):
    ax.spines[["right", "top"]].set_visible(False)
    if grid:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e4e4", lw=.5)


def foot(fig, text, y=.025):
    fig.text(.5, y, text, ha="center", va="bottom", fontsize=9, color="#454545")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data").mkdir(exist_ok=True)
    assert load("independent_verification.json")["passed"]
    source_names = [
        "predictions_full_calendar.csv", "pooled_metrics.csv", "mean_seed_metrics.csv",
        "fold_metrics.csv", "all_qualifications.json", "adoption_decision.json",
        "independent_verification.json",
    ]
    hashes = {str(SRC / f): sha(SRC / f) for f in source_names}
    pred = read("predictions_full_calendar.csv")
    pred["date"] = pd.to_datetime(pred["date"])
    assert pred["date"].max() <= pd.Timestamp("2021-02-21")
    assert not pred.duplicated(["fold", "seed", "arm", "date"]).any()
    assert set(pred.seed) == set(SEEDS)
    metrics = read("pooled_metrics.csv")
    saved_means = read("mean_seed_metrics.csv").set_index("arm")
    qual = pd.DataFrame(load("all_qualifications.json"))
    assert set(qual.seed) == set(SEEDS) and len(qual) == 18
    reference = pred[(pred.arm == "R22") & (pred.seed == 42)].sort_values("date")
    assert len(reference) == 1089 and int(reference.evaluable.sum()) == 1020
    assert int((reference.loc[reference.evaluable, "reference_pm25"] > 75).sum()) == 117
    checked = []
    for (seed, arm), group in pred.groupby(["seed", "arm"], sort=True):
        g = group.sort_values("date")
        assert g.date.tolist() == reference.date.tolist()
        assert g.evaluable.tolist() == reference.evaluable.tolist()
        np.testing.assert_allclose(g.reference_pm25, reference.reference_pm25, equal_nan=True)
        a = g[g.evaluable]
        y, yhat = a.reference_pm25.to_numpy(), a.predicted_pm25.to_numpy()
        assert np.isfinite(yhat).all()
        error, high = yhat-y, y > 75
        row = {
            "seed": int(seed), "arm": arm, "n": len(a), "n_high": int(high.sum()),
            "rmse_all": float(np.sqrt(np.mean(error**2))),
            "rmse_high": float(np.sqrt(np.mean(error[high]**2))),
            "rmse_clean": float(np.sqrt(np.mean(error[~high]**2))),
            "r2": float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),
            "bias_high": float(error[high].mean()),
            "high_above_identity": int((error[high] > 0).sum()),
            "high_below_identity": int((error[high] < 0).sum()),
            "high_equal_identity": int((error[high] == 0).sum()),
        }
        saved = metrics[(metrics.seed == seed) & (metrics.arm == arm)].iloc[0]
        for key in ["rmse_all", "rmse_high", "rmse_clean"]:
            assert abs(row[key]-saved[key]) < 1e-10
        checked.append(row)
    checked = pd.DataFrame(checked)
    means = metrics.groupby("arm").mean(numeric_only=True)
    for key in ["rmse_all", "rmse_high", "rmse_clean", "matched_peak_time_mae"]:
        np.testing.assert_allclose(means.loc[ARMS, key], saved_means.loc[ARMS, key], atol=1e-10)
    checked.to_csv(OUT / "data/逐seed散点与误差指标.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(OUT / "data/逐seed全部指标.csv", index=False, encoding="utf-8-sig")
    qual[["fold", "seed", "route", "old_qualified", "qualified"]].to_csv(
        OUT / "data/生成集合资格.csv", index=False, encoding="utf-8-sig")
    style()
    figures = []
    combined = PdfPages(OUT / "当前实验成果_全部图.pdf")

    def save(fig, stem):
        fig.canvas.draw()
        for ext in ["png", "pdf", "svg"]:
            fig.savefig(OUT / f"{stem}.{ext}")
        combined.savefig(fig)
        figures.append(stem)
        plt.close(fig)

    # 1. All arms, all seeds; range bars are not confidence intervals.
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.8), sharey=True)
    keys = ["rmse_all", "rmse_high", "rmse_clean"]
    titles = ["(a) 整体 · 1020日", "(b) 高值日 · 117日", "(c) 普通日 · 903日"]
    for ax, key, title in zip(axes, keys, titles):
        values = metrics.pivot(index="arm", columns="seed", values=key).loc[ARMS, SEEDS]
        lower, upper = values.min().min(), values.max().max()
        span = upper-lower
        ax.set_xlim(lower-.17*span, upper+.43*span)
        for i, (arm, col) in enumerate(zip(ARMS, COLORS)):
            vals = values.loc[arm].to_numpy()
            ax.hlines(i, vals.min(), vals.max(), color=col, lw=1.8)
            ax.scatter(vals, i+np.array([-.09, 0, .09]), s=13, color=col, alpha=.55, zorder=3)
            ax.scatter(vals.mean(), i, s=40, color=col, edgecolors="white", lw=.5, zorder=4)
            ax.text(.99, i, f"{vals.mean():.3f}", ha="right", va="center",
                    transform=ax.get_yaxis_transform(), color=col, fontsize=10)
        ax.axvline(means.loc["R22", key], color="#999999", ls=":", lw=.8)
        ax.axhspan(3.55, 4.45, color=BLUE, alpha=.055, lw=0)
        ax.set_title(title, loc="left", pad=12)
        ax.set_xlabel(f"RMSE / ({UNIT})")
        ax.set_yticks(range(len(ARMS)))
        ax.tick_params(axis="y", length=0, pad=9)
        ax.set_ylim(len(ARMS)-.55, -.55)
        clean(ax)
    axes[0].set_yticklabels(LABELS, fontsize=10)
    fig.subplots_adjust(left=.285, right=.98, top=.88, bottom=.18, wspace=.22)
    foot(fig, "大点与数字为三seed均值，横线为seed最小—最大范围；虚线为未扩充基线。高值日：参考值 >75 μg·m⁻³。")
    save(fig, "01_全部方案误差对比")

    # 2. Both methods and every seed. No averaged prediction labelled as a seed RMSE.
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.6), sharex=True, sharey=True)
    scatter_data = []
    for row_index, arm in enumerate(["R22", "G_phys_pool"]):
        for col_index, seed in enumerate(SEEDS):
            ax = axes[row_index, col_index]
            a = pred[(pred.arm == arm) & (pred.seed == seed) & pred.evaluable].sort_values("date")
            high = a.reference_pm25 > 75
            y, yhat = a.reference_pm25, a.predicted_pm25
            ax.plot([0, 300], [0, 300], color=BLACK, ls="--", lw=.8, zorder=1)
            ax.scatter(y[~high], yhat[~high], s=9, color=GREY, alpha=.36, linewidths=0, zorder=2)
            ax.scatter(y[high], yhat[high], s=23, facecolors="none",
                       edgecolors=ORANGE if row_index == 0 else BLUE, lw=.75, zorder=3)
            ax.set_xlim(0, 300); ax.set_ylim(0, 300); ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([0, 75, 150, 225, 300]); ax.set_yticks([0, 75, 150, 225, 300])
            row = checked[(checked.arm == arm) & (checked.seed == seed)].iloc[0]
            text = (f"$R^2$ = {row.r2:.3f}\nRMSE = {row.rmse_all:.3f}\n"
                    f"高值RMSE = {row.rmse_high:.3f}")
            ax.text(.05, .95, text, transform=ax.transAxes, va="top", fontsize=10)
            name = "未扩充" if row_index == 0 else "物化GAN · 配额修复"
            ax.set_title(f"({chr(97+row_index*3+col_index)}) {name} · seed {seed}", loc="left", fontsize=10.5, pad=8)
            if row_index == 1:
                ax.set_xlabel(f"档案日均参考 / ({UNIT})")
            if col_index == 0:
                ax.set_ylabel(f"估计浓度 / ({UNIT})")
            clean(ax)
            scatter_data.append(a.assign(panel=f"{row_index+1}-{col_index+1}"))
    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor=GREY, markeredgewidth=0, markersize=5,
               label="参考值 ≤75"),
        Line2D([], [], marker="o", color="none", markeredgecolor=BLACK, markerfacecolor="none", markersize=5,
               label="参考值 >75"),
        Line2D([], [], color=BLACK, ls="--", lw=.9, label="1∶1线"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .045), ncol=3, frameon=False, fontsize=10)
    foot(fig, "各面板均为1020个日期，含117个高值日；同一批日期、相同坐标尺度。")
    fig.subplots_adjust(left=.075, right=.98, bottom=.15, top=.94, hspace=.27, wspace=.15)
    save(fig, "02_参考值与估计值_全部seed")
    pd.concat(scatter_data).to_csv(OUT / "data/散点图逐日数据.csv", index=False, encoding="utf-8-sig")

    # Time series helper: a full calendar is kept, and missing inputs are never bridged.
    def draw_series(ax, ref, show_missing=True):
        dates = ref.date.to_numpy()
        valid = ref.evaluable.to_numpy()
        if show_missing:
            for day in ref.loc[~ref.evaluable, "date"]:
                ax.axvspan(day-pd.Timedelta(hours=12), day+pd.Timedelta(hours=12),
                           color="#ececec", lw=0, zorder=0)
        ax.plot(dates, ref.reference_pm25, color=BLACK, lw=1, label="档案日均参考",
                marker="o" if len(ref)<20 else None, ms=2.3, zorder=3)
        if len(ref)>=20:
            finite=np.isfinite(ref.reference_pm25.to_numpy())
            isolated=finite & ~np.r_[False, finite[:-1]] & ~np.r_[finite[1:], False]
            ax.scatter(dates[isolated], ref.reference_pm25.to_numpy()[isolated],
                       color=BLACK, s=7, zorder=3)
        for arm, color, label, line in [
            ("R22", ORANGE, "未扩充", "--"),
            ("G_phys_pool", BLUE, "物化GAN · 配额修复", "-"),
        ]:
            a = pred[pred.arm == arm].pivot(index="date", columns="seed", values="predicted_pm25").reindex(ref.date)
            avg = a.mean(axis=1).to_numpy(copy=True)
            avg[~valid] = np.nan
            ax.plot(dates, avg, color=color, lw=1.05, ls=line, label=label, zorder=4 if arm == "G_phys_pool" else 2)
            if arm == "G_phys_pool":
                lower = a.min(axis=1).to_numpy(copy=True); upper = a.max(axis=1).to_numpy(copy=True)
                lower[~valid] = np.nan; upper[~valid] = np.nan
                ax.fill_between(dates, lower, upper, color=color, alpha=.2, lw=0, zorder=2)
        ax.set_ylim(0, 305); ax.set_yticks([0, 75, 150, 225, 300])
        ax.set_ylabel(f"PM₂.₅ / ({UNIT})")
        clean(ax)

    fig, axes = plt.subplots(3, 1, figsize=(11.8, 7.8))
    for i, fold in enumerate(["2018", "2019", "2020"]):
        ax = axes[i]
        ref = reference[reference.fold == fold]
        draw_series(ax, ref)
        ax.set_title(f"({chr(97+i)}) {ref.date.min():%Y-%m-%d}—{ref.date.max():%Y-%m-%d}"
                     f"   可评价 {ref.evaluable.sum()}/{len(ref)} 日", loc="left", fontsize=11, pad=7)
        ax.set_xlim(ref.date.min(), ref.date.max())
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Patch(facecolor=BLUE, alpha=.2), Patch(facecolor="#ececec")]
    labels += ["三seed最小—最大范围", "不可评价日期"]
    fig.legend(handles, labels, ncol=5, loc="upper center", frameon=False, bbox_to_anchor=(.53, .995), fontsize=9.5)
    foot(fig, "逐日值直接连线，缺失处断开；估计曲线为三seed均值。灰带共69日，未填补。")
    fig.subplots_adjust(left=.075, right=.985, top=.91, bottom=.08, hspace=.42)
    save(fig, "03_三个历史时段逐日对照")

    # Fixed case dates chosen in the pre-existing discussion, including the disputed date.
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.25), sharey=True)
    for ax, date, letter in zip(axes, ["2018-12-01", "2019-09-21", "2021-01-05"], "abc"):
        centre = pd.Timestamp(date)
        ref = reference[reference.date.between(centre-pd.Timedelta(days=5), centre+pd.Timedelta(days=5))]
        draw_series(ax, ref)
        ax.axvline(centre, color="#888888", ls=":", lw=.7, zorder=0)
        ax.set_title(f"({letter}) {date}", loc="left")
        ax.set_xlim(ref.date.min()-pd.Timedelta(hours=8), ref.date.max()+pd.Timedelta(hours=8))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_xlabel("日期（月—日）")
        if letter != "a": ax.set_ylabel("")
        if date == "2019-09-21":
            ax.plot([centre], [196.0421584685], "x", color=RED, ms=7, mew=1.5)
            ax.annotate("原表196.04\n来源未明，当日缺档", xy=(centre, 196.0421584685),
                        xytext=(.07, .87), textcoords="axes fraction", ha="left", va="top",
                        color=RED, fontsize=10,
                        arrowprops={"arrowstyle":"-", "color":RED, "lw":.7})
    handles, labels = axes[0].get_legend_handles_labels()
    handles += [Patch(facecolor=BLUE, alpha=.2), Patch(facecolor="#ececec")]
    labels += ["三seed范围", "不可评价日期"]
    fig.legend(handles, labels, ncol=5, loc="upper center", frameon=False, fontsize=9.5)
    foot(fig, "估计曲线为三seed均值。第一、第三峰此前已对齐；第二峰保持缺失，未用估计值替换原标签。")
    fig.subplots_adjust(left=.065, right=.985, top=.8, bottom=.22, wspace=.15)
    save(fig, "04_三个固定峰值复核")

    # 5. Report qualification and timing alongside amplitude gains.
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.4))
    counts = qual.groupby("route")[["old_qualified", "qualified"]].sum()
    ax = axes[0]
    x = np.arange(2); w = .30
    old = counts.loc[["no_cov", "phys"], "old_qualified"].to_numpy(dtype=float)
    new = counts.loc[["no_cov", "phys"], "qualified"].to_numpy(dtype=float)
    ax.bar(x-w/2, old, width=w, color="#b5b7b8", label="原分配")
    ax.bar(x+w/2, new, width=w, color=BLUE, label="配额修复")
    for xx, a, b in zip(x, old, new):
        ax.text(xx-w/2, a+.16, f"{int(a)}/9", ha="center", fontsize=10)
        ax.text(xx+w/2, b+.16, f"{int(b)}/9", ha="center", fontsize=10, color=BLUE)
    ax.set_xticks(x, ["关闭DI/RI损失", "开启DI/RI损失"], fontsize=10)
    ax.set_ylim(0, 9.9); ax.set_yticks(range(0, 10, 3))
    ax.axhline(9, color="#999999", lw=.7, ls=":")
    ax.set_ylabel("合格集合数")
    ax.set_title("(a) 生成集合完整验收", loc="left", pad=12)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    clean(ax)

    ax = axes[1]
    for i, seed in enumerate(SEEDS):
        old = metrics[(metrics.seed==seed) & (metrics.arm=="R22")].iloc[0].matched_peak_time_mae
        new = metrics[(metrics.seed==seed) & (metrics.arm=="G_phys_pool")].iloc[0].matched_peak_time_mae
        ax.plot([i-.18, i+.18], [old, new], color="#aaaaaa", lw=1)
        ax.scatter(i-.18, old, color=BLACK, s=30, zorder=3)
        ax.scatter(i+.18, new, color=BLUE, s=32, zorder=3)
        ax.text(i-.18, old-.014, f"{old:.3f}", ha="center", va="top", fontsize=9)
        ax.text(i+.18, new+.011, f"{new:.3f}", ha="center", va="bottom", fontsize=9, color=BLUE)
    ax.set_xticks(range(3), [str(s) for s in SEEDS])
    ax.set_xlabel("随机种子")
    ax.set_ylim(0, .255); ax.set_xlim(-.5, 2.5)
    ax.set_yticks([0, .05, .10, .15, .20, .25])
    ax.set_ylabel("匹配峰时MAE / 天")
    ax.set_title("(b) 峰值时间误差", loc="left", pad=12)
    clean(ax)

    ax = axes[2]
    keys = ["n_missed_events", "n_false_predicted_events"]
    for i, key in enumerate(keys):
        for dx, arm, col in [(-.16, "R22", BLACK), (.16, "G_phys_pool", BLUE)]:
            vals = metrics[metrics.arm==arm].set_index("seed").loc[SEEDS, key].to_numpy(dtype=float)
            avg=vals.mean()
            ax.vlines(i+dx, vals.min(), vals.max(), color=col, lw=1.2)
            ax.scatter(i+dx+np.array([-.035, 0, .035]), vals, color=col, s=12, alpha=.5)
            ax.scatter(i+dx, avg, color=col, s=38, zorder=3)
            ax.text(i+dx, vals.max()+.22, f"{avg:.2f}", ha="center", fontsize=10, color=col)
    ax.set_xticks([0,1], ["漏报", "误报"])
    ax.set_xlim(-.55, 1.55); ax.set_ylim(0, 10)
    ax.set_ylabel("污染片段数 / 三seed均值")
    ax.set_title("(c) 过程识别", loc="left", pad=12)
    clean(ax)
    leg = [Line2D([], [], marker="o", color=BLACK, ls="", label="未扩充"),
           Line2D([], [], marker="o", color=BLUE, ls="", label="物化GAN · 配额修复")]
    fig.legend(handles=leg, loc="upper center", bbox_to_anchor=(.7, .99), ncol=2, frameon=False, fontsize=10)
    foot(fig, "每条生成路线9组（3历史折×3seed）；不合格集合回退。时间误差仅统计已匹配片段，须结合漏报解读。")
    fig.subplots_adjust(left=.065, right=.975, bottom=.21, top=.80, wspace=.40)
    save(fig, "05_扩充资格与峰时表现")
    combined.close()

    reduction = {
        k: float(100*(1-means.loc["G_phys_pool", k]/means.loc["R22", k]))
        for k in ["rmse_all", "rmse_high", "rmse_clean"]
    }
    manifest = {
        "source_hashes": hashes, "figures": figures,
        "evaluation_dates": 1020, "calendar_dates": 1089, "high_days": 117,
        "date_max": str(pred.date.max().date()), "seeds": SEEDS,
        "metric_recalculation_matches": True, "common_dates_verified": True,
        "new_training_runs": 0, "filled_missing_targets": 0, "shifted_curves": False,
        "mean_seed_reduction_percent": reduction,
        "physics_banks_qualified": int(counts.loc["phys","qualified"]),
        "adopt": load("adoption_decision.json")["adopt"],
        "second_peak_solved": False,
        "visual_review_complete": False,
    }
    assert all(sha(p)==v for p,v in hashes.items())
    (OUT/"verification.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT/"图示说明.txt").write_text(
        "长沙当天PM2.5估计；截至2026-10-21的固定结果可视化。\n"
        "使用档案重建参考，非原CTGAN表的直接对照。1020个共同可评价日，69个日期不可评价。\n"
        "各表指标先逐seed合并三折计算，再取seed均值；散点图逐seed单独计算。\n"
        "逐日图与固定峰值图：曲线为三seed估计均值，阴影为最小—最大范围；不是置信区间。\n"
        "关闭DI/RI损失仍保留其他生成边界、峰值惩罚与质量验收；不称为完全无约束。\n"
        "历史时期已反复用于开发，属于探索性结果；本次无新增训练、无外层测试。\n"
        "新参考2019-09-21不可核验，未替换原标签。第一、第三峰在旧模型中已对齐。\n"
        "GAN属于强制机制对照：三个折的B均未触发专利B<0.60扩充门槛。\n"
        f"数据来源目录：{SRC}\n",
        encoding="utf-8")
    with zipfile.ZipFile(OUT/"当前实验成果_图片与矢量图.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for stem in figures:
            for ext in ["png", "pdf", "svg"]:
                f=OUT/f"{stem}.{ext}";z.write(f, f.name)
        for name in ["当前实验成果_全部图.pdf", "图示说明.txt"]:
            z.write(OUT/name, name)
        for f in (OUT/"data").glob("*.csv"):z.write(f, f"data/{f.name}")
    print(json.dumps({k:v for k,v in manifest.items() if k!="source_hashes"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
