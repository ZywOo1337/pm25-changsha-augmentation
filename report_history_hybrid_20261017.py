"""Read-only report of the frozen history-compatible GAN inner pilot.

Reads saved CSV/JSON outcomes and code hashes only. Missing qualification or
prediction results remain explicit; reused trajectories never count as fits.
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
import report_seasonal_pilot_20261017 as saved_checks


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/history_compatible_hybrid_20261017"
PREVIOUS = ROOT / "outputs/seasonal_hybrid_pilot_20261017"
SEEDS = (42, 2026, 3407)
ARMS = ("A", "B", "P0", "P1", "Q0", "Q1")
GAN_ARMS = ("P0", "P1", "Q0", "Q1")
NEW_ARMS = ("P1", "Q0", "Q1")
POLICIES = ("selected", "fixed200")
LABELS = {"A": "真实数据", "B": "匹配重采样", "P0": "类均值基点",
          "P1": "类均值＋历史损失", "Q0": "历史气象基点", "Q1": "历史气象＋历史损失"}
COLORS = {"A": "#0072B2", "B": "#999999", "P0": "#56B4E9", "P1": "#009E73",
          "Q0": "#E69F00", "Q1": "#D55E00"}
RMSES = ("rmse_all", "rmse_high", "rmse_clean", "rmse_transition_down")
RLABELS = ("整体", "高值日", "普通日", "消散转折日")
EVENTS = ("event_peak_amplitude_rmse", "n_missed_events", "matched_peak_time_absolute_error_sum")
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def track(path):
    path = Path(path).resolve()
    if path.suffix.lower() not in (".csv", ".json", ".py") or path.name == "supplied_data.csv":
        raise ValueError(f"Not a saved report outcome or code hash: {path}")
    digest = sha(path)
    if str(path) in HASHES and HASHES[str(path)] != digest:
        raise ValueError(f"Report input changed: {path}")
    HASHES[str(path)] = digest
    return path


def csv(path):
    return pd.read_csv(track(path), float_precision="round_trip")


def read(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def boolean(value):
    return saved_checks.boolean(value)


def fmt(value, n=2):
    return "—" if pd.isna(value) else f"{float(value):.{n}f}"


def normalise(frame):
    frame = frame.copy()
    if not frame.arm.isin(ARMS).all() or not frame.seed.isin(SEEDS).all():
        raise ValueError("Unexpected arm/seed; retain the complete predefined design.")
    frame["seed"] = frame.seed.astype(int)
    return frame


def predictions(out, metrics):
    if metrics.duplicated(["seed", "arm", "policy"]).any():
        raise ValueError("Duplicate prediction rows.")
    frames, rows, checks = {}, [], []
    for row in metrics.to_dict("records"):
        seed, arm, policy = int(row["seed"]), row["arm"], row["policy"]
        if policy not in POLICIES:
            raise ValueError("Unfrozen epoch policy.")
        path = Path(row["prediction_path"])
        path = (path if path.is_absolute() else out / path).resolve()
        allowed = PREVIOUS if arm in ("A", "B") else out
        if not path.is_relative_to(allowed):
            raise ValueError(f"Prediction provenance disagrees with its arm: {path}")
        frame = csv(path)
        frame["date"] = pd.to_datetime(frame.date)
        np.testing.assert_array_equal(frame.date, pd.date_range("2021-03-01", "2022-02-28", freq="D"))
        y, p, lag = (frame[k].to_numpy(float) for k in ("observed_pm25", "predicted_pm25", "observed_lag1"))
        if not np.isfinite(np.column_stack((y, p, lag))).all() or (p < 0).any():
            raise ValueError("Nonfinite/negative predictions cannot be omitted.")
        err, high, delta = p-y, y > 75, y-lag
        recomputed = {"n": len(y), "rmse_all": float(np.sqrt(np.mean(err**2))),
                      "mae": float(np.mean(abs(err))), "bias_all": float(np.mean(err)),
                      "r2": float(1-np.sum(err**2)/np.sum((y-y.mean())**2)),
                      "false_alarm_count": int(((p > 75) & ~high).sum()),
                      "missed_high_count": int(((p <= 75) & high).sum()),
                      "n_negative_prediction": int((p < 0).sum())}
        for key, mask in (("high", high), ("clean", ~high), ("gt115", y > 115), ("gt150", y > 150),
                          ("high_rise", high & (delta > 0)), ("high_fall", high & (delta < 0)),
                          ("transition_down", (lag > 75) & ~high)):
            e = err[mask]
            recomputed.update({"n_"+key: int(mask.sum()),
                               "rmse_"+key: float(np.sqrt(np.mean(e**2))) if len(e) else np.nan,
                               "mae_"+key: float(np.mean(abs(e))) if len(e) else np.nan,
                               "bias_"+key: float(np.mean(e)) if len(e) else np.nan})
        peak, pred_peak = int(y.argmax()), int(p.argmax())
        recomputed.update(peak_observed=float(y[peak]), peak_prediction=float(p[peak]),
                          maximum_prediction=float(p[pred_peak]),
                          global_peak_date_offset_days=int(pred_peak-peak))
        maximum_error = 0.
        for key, expected in recomputed.items():
            if key in row:
                actual = float(row[key])
                if not np.isclose(actual, expected, atol=1e-9, rtol=1e-10, equal_nan=True):
                    raise ValueError(f"Prediction metric mismatch: {seed}/{arm}/{policy}/{key}")
                if np.isfinite(expected):
                    maximum_error = max(maximum_error, abs(actual-expected))
        row.update(recomputed)
        rows.append(row)
        frames[seed, arm, policy] = frame
        checks.append(dict(seed=seed, arm=arm, policy=policy, prediction_path=str(path), n=len(y),
                           maximum_metric_error=maximum_error))
    reference = next(iter(frames.values()))
    for frame in frames.values():
        for key in ("date", "observed_pm25", "observed_lag1"):
            np.testing.assert_array_equal(frame[key], reference[key])
    return pd.DataFrame(rows), frames, pd.DataFrame(checks)


def qualification(generation):
    if len(generation) != 12 or generation.duplicated(["seed", "arm"]).any() or set(
            generation[["seed", "arm"]].itertuples(index=False, name=None)) != {
                (seed, arm) for seed in SEEDS for arm in GAN_ARMS}:
        raise ValueError("Need all twelve frozen generation results.")
    result = {(seed, arm): True for seed in SEEDS for arm in ("A", "B")}
    for row in generation.to_dict("records"):
        if int(row["n_requested"]) != 109 or not 0 <= int(row["n_accepted"]) <= 109:
            raise ValueError("The fixed 109-slot budget changed.")
        complete = boolean(row["quota_complete"])
        if complete != (int(row["n_accepted"]) == 109):
            raise ValueError("Saved quota status disagrees with accepted count.")
        result[int(row["seed"]), row["arm"]] = boolean(row["qualified"]) and complete
    return result


def candidate_counts(generation):
    """Saved candidate counts, never the nominal run_complete budget field."""
    counts = {"actual_new_raw_candidates": 0, "reused_raw_candidates": 0,
              "planned_new_raw_candidates": 9*109*64, "planned_reused_raw_candidates": 3*109*64}
    for row in generation.to_dict("records"):
        failed = row["reason"] == "GAN_training_failed"
        value = row.get("candidates", np.nan)
        actual = 0 if pd.isna(value) else int(value)
        if (failed and actual != 0) or (not failed and actual != 109*64):
            raise ValueError("The saved actual candidate count disagrees with its terminal status.")
        key = "reused_raw_candidates" if row["arm"] == "P0" else "actual_new_raw_candidates"
        counts[key] += actual
    return counts


def summaries(metrics, qualified):
    rows = []
    for policy in POLICIES:
        for arm in ARMS:
            part = metrics.loc[metrics.policy.eq(policy) & metrics.arm.eq(arm)]
            complete = len(part) == 3 and set(part.seed) == set(SEEDS) and all(
                qualified[seed, arm] for seed in SEEDS)
            row = dict(policy=policy, arm=arm, n_evaluated=len(part), n_expected=3,
                       n_qualified=sum(qualified[seed, arm] for seed in SEEDS),
                       complete_three_seed_group=bool(complete))
            for key in (*RMSES, *EVENTS, "n_observed_events", "n_matched_events"):
                row[key+"_mean"] = float(part[key].mean()) if complete else np.nan
                row[key+"_sd"] = float(part[key].std(ddof=1)) if complete else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def contrasts(metrics, qualified):
    index = metrics.set_index(["seed", "arm", "policy"])
    definitions = [(f"{arm}-A", ((arm, 1), ("A", -1))) for arm in ARMS[1:]]
    definitions += [("P1-P0", (("P1", 1), ("P0", -1))), ("Q1-Q0", (("Q1", 1), ("Q0", -1))),
                    ("Q0-P0", (("Q0", 1), ("P0", -1))), ("Q1-P1", (("Q1", 1), ("P1", -1))),
                    ("(Q1-Q0)-(P1-P0)", (("Q1", 1), ("Q0", -1), ("P1", -1), ("P0", 1)))]
    rows = []
    for policy in POLICIES:
        for label, terms in definitions:
            for seed in SEEDS:
                complete = all((seed, arm, policy) in index.index and qualified[seed, arm] for arm, _ in terms)
                row = dict(seed=seed, policy=policy, contrast=label, complete_pair=complete)
                for key in (*RMSES, *EVENTS):
                    row["difference_"+key] = sum(sign*float(index.loc[seed, arm, policy][key])
                                                   for arm, sign in terms) if complete else np.nan
                rows.append(row)
    pairs = pd.DataFrame(rows)
    groups = []
    for (policy, label), part in pairs.groupby(["policy", "contrast"], sort=False):
        complete = len(part) == 3 and bool(part.complete_pair.all())
        row = dict(policy=policy, contrast=label, n_complete_pairs=int(part.complete_pair.sum()),
                   complete_three_seed_contrast=complete)
        for key in (*RMSES, *EVENTS):
            row["difference_"+key+"_mean"] = float(part["difference_"+key].mean()) if complete else np.nan
            row["difference_"+key+"_sd"] = float(part["difference_"+key].std(ddof=1)) if complete else np.nan
        groups.append(row)
    return pairs, pd.DataFrame(groups)


def screening(saved, metrics, qualified):
    if saved.get("primary_candidate") != "Q1" or saved.get("primary_policy") != "selected":
        raise ValueError("Cannot switch primary candidate/policy after seeing outcomes.")
    index = metrics.set_index(["seed", "arm", "policy"])
    rows = []
    for item in saved["results"]:
        seed = int(item["seed"])
        available = qualified[seed, "Q1"] and (seed, "Q1", "selected") in index.index
        requirements = {}
        if available:
            a, q = index.loc[seed, "A", "selected"], index.loc[seed, "Q1", "selected"]
            requirements = dict(high_lower=bool(q.rmse_high < a.rmse_high), all_not_worse=bool(q.rmse_all <= a.rmse_all),
                clean_not_worse=bool(q.rmse_clean <= a.rmse_clean),
                transition_not_worse=bool(q.rmse_transition_down <= a.rmse_transition_down),
                event_amplitude_lower=bool(q.event_peak_amplitude_rmse < a.event_peak_amplitude_rmse),
                missed_events_not_more=bool(q.n_missed_events <= a.n_missed_events),
                event_time_total_error_not_more=bool(q.matched_peak_time_absolute_error_sum <= a.matched_peak_time_absolute_error_sum))
            if item.get("requirements") != requirements:
                raise ValueError("Saved seven-part decision disagrees with outcomes.")
        passed = bool(available and all(requirements.values()))
        if boolean(item["qualified"]) != available or boolean(item["passed"]) != passed:
            raise ValueError("Saved primary screening status disagrees.")
        rows.append(dict(seed=seed, qualified=available, passed=passed, **requirements))
    if len(rows) != 3 or {r["seed"] for r in rows} != set(SEEDS) or boolean(saved["all_three_passed"]) != all(r["passed"] for r in rows):
        raise ValueError("Screening must retain all prespecified seeds.")
    return pd.DataFrame(rows)


def missing(ax, label="未训练预测器"):
    ax.text(.5, .5, label, ha="center", va="center", transform=ax.transAxes, fontproperties=cjk(8), color="#666666")


def metric_figure(report, metrics, group):
    """Dot estimates use a declared, compact numeric axis; no missing zeroes."""
    style()
    folder = report / "figures"
    folder.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.0), constrained_layout=True)
    for i, (ax, metric, title) in enumerate(zip(axes.flat, RMSES, RLABELS)):
        axes_style(ax)
        ax.set_title(f"{'abcd'[i]}. {title}", loc="left", fontproperties=cjk(8))
        for x, arm in enumerate(ARMS):
            sub = metrics.loc[metrics.arm.eq(arm) & metrics.policy.eq("selected")]
            aggregate = group.loc[group.arm.eq(arm) & group.policy.eq("selected")].iloc[0]
            if bool(aggregate.complete_three_seed_group):
                ax.errorbar(x, aggregate[metric+"_mean"], yerr=aggregate[metric+"_sd"], fmt="o",
                            ms=4, color=COLORS[arm], capsize=2, elinewidth=.7)
            else:
                ax.text(x, .04, "未拟合" if sub.empty else "未完整", ha="center",
                        transform=ax.get_xaxis_transform(), fontproperties=cjk(6))
            for j, seed in enumerate(SEEDS):
                point = sub.loc[sub.seed.eq(seed)]
                if len(point):
                    ax.scatter(x+(j-1)*.11, float(point.iloc[0][metric]), s=10, marker=("o", "s", "^")[j],
                               facecolors="none", edgecolors=COLORS[arm], linewidths=.6)
        ax.set_xticks(range(len(ARMS)), ARMS)
        ax.set_xlim(-.55, len(ARMS)-.45)
        values = metrics.loc[metrics.policy.eq("selected"), metric].dropna().to_numpy(float)
        means = group.loc[group.policy.eq("selected"), metric+"_mean"]
        sd = group.loc[group.policy.eq("selected"), metric+"_sd"]
        limits = np.r_[values, (means-sd).dropna(), (means+sd).dropna()]
        lo, hi = float(limits.min()), float(limits.max())
        padding = max((hi-lo)*.16, .08)
        ax.set_ylim(lo-padding, hi+padding)
        ax.set_ylabel("RMSE / (μg·m⁻³)", fontproperties=cjk(7))
    fig.supxlabel("实心：完整3seed均值±SD；空心○/□/△：seed42/2026/3407。数值轴为局部范围；缺失臂不画0点。", fontproperties=cjk(7))
    return save_figure(fig, folder, "Fig04_四项误差与全部seed")


def figures(report, metrics, frames, group, generation, qualified):
    style()
    folder = report / "figures"
    folder.mkdir(exist_ok=True)
    paths = []
    fig, ax = plt.subplots(figsize=(7.1, 2.35), constrained_layout=True)
    matrix = np.array([[int(generation.loc[generation.seed.eq(seed) & generation.arm.eq(arm), "n_accepted"].iloc[0])
                        for arm in GAN_ARMS] for seed in SEEDS])
    failed = np.array([[generation.loc[generation.seed.eq(seed) & generation.arm.eq(arm), "reason"].iloc[0]
                        == "GAN_training_failed" for arm in GAN_ARMS] for seed in SEEDS])
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#ECECEC")
    image = ax.imshow(np.ma.masked_where(failed, matrix), vmin=0, vmax=109, cmap=cmap, aspect="auto")
    for i, seed in enumerate(SEEDS):
        for j, arm in enumerate(GAN_ARMS):
            good = qualified[seed, arm]
            if failed[i, j]:
                item = generation.loc[generation.seed.eq(seed) & generation.arm.eq(arm)].iloc[0]
                label = "校准停止" if "History gradient calibration failed" in str(item.get("GAN_error", "")) else "训练失败"
                ax.text(j, i, label+"\n未生成候选", ha="center", va="center", fontproperties=cjk(8), color="#555555")
            else:
                ax.text(j, i, f"{matrix[i,j]}/109" + (" *" if good else ""), ha="center", va="center",
                        fontsize=9, color="white" if matrix[i,j] > 70 else "#222222")
    ax.set_xticks(range(4), [arm + "\n" + LABELS[arm] for arm in GAN_ARMS], fontproperties=cjk(7))
    ax.set_yticks(range(3), [str(s) for s in SEEDS])
    ax.set_ylabel("Seed")
    ax.set_title("完整候选配额；每槽64次，验收阈值固定", loc="left", fontproperties=cjk(9))
    ax.tick_params(length=0)
    cb = fig.colorbar(image, ax=ax, fraction=.024, pad=.025)
    cb.ax.set_ylabel("接受样本数", fontproperties=cjk(7))
    fig.supxlabel("P0复用上一轮F；*：109条完整且资格通过。灰格为校准／训练停止，未生成候选。", fontproperties=cjk(7))
    paths += save_figure(fig, folder, "Fig01_固定预算下的生成配额")

    # All six prespecified arms appear, including missing pools. No favourable seed is selected.
    shown = [frames[42, arm, "selected"] for arm in ARMS if (42, arm, "selected") in frames]
    maximum = max(100., 25*np.ceil(max(float(np.max(np.r_[f.observed_pm25, f.predicted_pm25])) for f in shown)/25))
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.9), constrained_layout=True)
    for i, (arm, ax) in enumerate(zip(ARMS, axes.flat)):
        axes_style(ax)
        ax.set_title(f"{'abcdef'[i]}. {arm}  {LABELS[arm]}", loc="left", fontproperties=cjk(7))
        ax.set(xlim=(0, maximum), ylim=(0, maximum), aspect="equal")
        ax.set_xticks(np.arange(0, maximum+1, 50))
        ax.set_yticks(np.arange(0, maximum+1, 50))
        if i >= 3: ax.set_xlabel("观测 / (μg·m⁻³)", fontproperties=cjk(7))
        if i % 3 == 0: ax.set_ylabel("预测 / (μg·m⁻³)", fontproperties=cjk(7))
        frame = frames.get((42, arm, "selected"))
        if frame is None:
            missing(ax)
            continue
        high = frame.observed_pm25.gt(75)
        ax.scatter(frame.loc[~high, "observed_pm25"], frame.loc[~high, "predicted_pm25"], s=7,
                   color="#AAAAAA", alpha=.65, edgecolors="none")
        ax.scatter(frame.loc[high, "observed_pm25"], frame.loc[high, "predicted_pm25"], s=14,
                   facecolors="none", edgecolors=COLORS[arm], linewidths=.65)
        ax.plot([0, maximum], [0, maximum], "--", color="#222222", lw=.7)
        row = metrics.loc[metrics.seed.eq(42) & metrics.arm.eq(arm) & metrics.policy.eq("selected")].iloc[0]
        ax.text(.04, .96, f"RMSE = {row.rmse_all:.2f}\n高值RMSE = {row.rmse_high:.2f}",
                transform=ax.transAxes, va="top", fontproperties=cjk(6))
    fig.supxlabel("固定seed42、selected；全部365天。空心点：观测>75；虚线：1:1；A/B为原有对照。", fontproperties=cjk(7))
    paths += save_figure(fig, folder, "Fig02_固定seed42_全部臂等轴散点")

    fig, axes = plt.subplots(2, 1, figsize=(7.1, 4.0), constrained_layout=True)
    reference = frames[42, "A", "selected"]
    for i, (ax, arm) in enumerate(zip(axes, ("A", "Q1"))):
        axes_style(ax)
        ax.set_title(f"{'ab'[i]}. {arm}  {LABELS[arm]}", loc="left", fontproperties=cjk(8))
        ax.plot(reference.date, reference.observed_pm25, color="#222222", lw=.7, label="观测")
        frame = frames.get((42, arm, "selected"))
        if frame is None:
            missing(ax, "Q1该seed未通过完整配额／资格，未训练预测器")
        else:
            ax.plot(frame.date, frame.predicted_pm25, color=COLORS[arm], lw=.75, label="预测")
        ax.set(xlim=(reference.date.min(), reference.date.max()), ylim=(0, maximum))
        ax.set_ylabel("PM₂.₅ / (μg·m⁻³)", fontproperties=cjk(7))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(prop=cjk(7), loc="upper right")
    fig.supxlabel("固定seed42；主要候选Q1与A；完整内部留出期，不挑选污染事件。", fontproperties=cjk(7))
    paths += save_figure(fig, folder, "Fig03_固定seed42_A与Q1完整时序")

    paths += metric_figure(report, metrics, group)

    # Exhaustively show every completed NEW trajectory, never pick a favourable
    # seed or replace the missing primary arm by the surviving secondary arm.
    completed_new = sorted((seed, arm) for seed in SEEDS for arm in NEW_ARMS
                           if (seed, arm, "selected") in frames)
    for number, (seed, arm) in enumerate(completed_new, start=5):
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.6), constrained_layout=True)
        displayed = [frames[seed, a, "selected"] for a in ("A", arm)]
        ceiling = max(100., 25*np.ceil(max(float(np.max(np.r_[f.observed_pm25, f.predicted_pm25])) for f in displayed)/25))
        for col, shown_arm in enumerate(("A", arm)):
            frame = frames[seed, shown_arm, "selected"]
            for i in range(2):
                axes_style(axes[i, col])
                axes[i, col].set_title(f"{'abcd'[i*2+col]}. {shown_arm}  {LABELS[shown_arm]}",
                                      loc="left", fontproperties=cjk(8))
            ax = axes[0, col]
            ax.plot(frame.date, frame.observed_pm25, lw=.7, color="#222222", label="观测")
            ax.plot(frame.date, frame.predicted_pm25, lw=.75, color=COLORS[shown_arm], label="预测")
            ax.set(xlim=(frame.date.min(), frame.date.max()), ylim=(0, ceiling))
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
            ax.set_ylabel("PM₂.₅ / (μg·m⁻³)", fontproperties=cjk(7))
            ax.legend(prop=cjk(7), loc="upper right")
            ax = axes[1, col]
            high = frame.observed_pm25.gt(75)
            ax.scatter(frame.loc[~high,"observed_pm25"],frame.loc[~high,"predicted_pm25"],s=8,
                       color="#AAAAAA",alpha=.65,edgecolors="none")
            ax.scatter(frame.loc[high,"observed_pm25"],frame.loc[high,"predicted_pm25"],s=17,
                       facecolors="none",edgecolors=COLORS[shown_arm],linewidths=.7)
            ax.plot([0,ceiling],[0,ceiling],"--",color="#222222",lw=.7)
            ax.set(xlim=(0,ceiling),ylim=(0,ceiling),aspect="equal")
            ax.set_xlabel("观测 / (μg·m⁻³)",fontproperties=cjk(7))
            ax.set_ylabel("预测 / (μg·m⁻³)",fontproperties=cjk(7))
            row = metrics.loc[metrics.seed.eq(seed)&metrics.arm.eq(shown_arm)&metrics.policy.eq("selected")].iloc[0]
            ax.text(.04,.96,f"RMSE = {row.rmse_all:.2f}\n高值RMSE = {row.rmse_high:.2f}",
                    transform=ax.transAxes,va="top",fontproperties=cjk(7))
        count = sum((s,arm,"selected") in frames for s in SEEDS)
        fig.supxlabel(f"全部已完成新预测：{arm} seed{seed}；该臂仅{count}/3个seed，不能作完整三seed结论。",
                      fontproperties=cjk(7))
        paths += save_figure(fig,folder,f"Fig{number:02d}_全部新预测_{arm}_seed{seed}")
    return paths


def markdown(report, completion, metrics, group, generation, fits, paired, gate):
    nqualified = int(sum(boolean(v) for v in generation.qualified))
    new_gan = fits.loc[fits.fit_type.eq("GAN") & fits.actual_new_fits.gt(0)]
    failed_fits = new_gan.loc[~new_gan.status.eq("completed")]
    counts = candidate_counts(generation)
    lines = ["# 历史相容GAN：内部实验结果", "",
             f"新增GAN拟合{int(completion['actual_new_GAN_fits'])}次，新增预测器拟合"
             f"{int(completion['actual_new_MLP_fits'])}次。另复用3个P0生成器和6条A/B预测轨迹，复用不计为新增训练。",
             f"新增GAN中{int(new_gan.status.eq('completed').sum())}次完成，{len(failed_fits)}次未完成；"
             f"四个GAN臂共12项预定生成任务，其中{nqualified}项通过完整109条配额及共同验收。"
             "配额未完整的臂不使用部分合成池训练。", "",
             f"实际新增原始候选{counts['actual_new_raw_candidates']:,}条，复用原始候选{counts['reused_raw_candidates']:,}条。"
             f"新增预定候选上限为{counts['planned_new_raw_candidates']:,}条；校准停止的任务没有生成候选。"
             "run_complete中的new_candidates是预定预算字段，不将其当成实际生成数量。", "",
             "|臂|气象生成基点|历史包络软损失|来源|", "|---|---|---|---|",
             "|A|无扩充|不适用|复用真实数据预测器|", "|B|无生成|不适用|复用匹配重采样预测器|",
             "|P0|AP类均值|无|复用上一轮F|", "|P1|AP类均值|有|新增3seed|",
             "|Q0|历史最后一天的17项气象／污染环境量|无|新增3seed|",
             "|Q1|历史最后一天的17项气象／污染环境量|有|新增3seed|", "",
             "P0/P1/Q0/Q1均保留季节条件和DI/RI关联软惩罚；PM基点保持AP类均值。"
             "所谓历史气象基点实际包含17项原始环境变量，不改变7天真实历史窗口。"
             "历史软损失惩罚21项日变化超出真实训练范围的幅度，PM变化在log1p尺度计算，"
             "其余变量在原始尺度计算，并按真实训练变化的总体标准差归一化。"
             "权重以训练内初始梯度比例ρ=0.1一次校准，此后固定；不用验证结果调权重。", "",
             "每个seed仍是相同109个来源槽位、每槽64个候选。硬验收、历史经验范围及容差保持不变，"
             "未增加候选，也未通过放宽门槛改写上一轮失败。"
             "历史包络是经验检查，不是物理定律；DI/RI代理关联也不能认证化学守恒。", "",
             "## 生成配额", "", "|seed|P0|P1|Q0|Q1|", "|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        sub = generation.loc[generation.seed.eq(seed)].set_index("arm")
        cells = []
        for arm in GAN_ARMS:
            row = sub.loc[arm]
            cells.append("训练失败，未生成候选" if row["reason"] == "GAN_training_failed" else
                         f"{int(row['n_accepted'])}/109"+("（通过）" if boolean(row["qualified"]) else "（未通过）"))
        lines.append(f"|{seed}|"+"|".join(cells)+"|")
    if len(failed_fits):
        lines += ["", "训练失败与配额未达标分别记账，不将未生成候选的臂画成0条有效生成结果。", "",
                  "|seed|臂|训练终止原因|", "|---:|---|---|"]
        for row in failed_fits.to_dict("records"):
            lines.append(f"|{int(row['seed'])}|{row['arm']}|{row.get('error', row['status'])}|")
    lines += ["", "验收率提高只说明生成与历史检查更相容，不能等同于高值预测改善。"
              "qualified没有DI/RI方向硬筛选；最终相关方向仍需看生成实测汇总。", "",
              "## 预测结果", "", "selected为200轮中首个内部整体RMSE最小轮次；fixed200为同一轨迹的辅助对照。"
              "主要候选固定为Q1，不能看结果后改成其他臂或其他轮次规则。", "",
              "|轮次规则|臂|完整seed数|整体RMSE|高值RMSE|普通日RMSE|转折RMSE|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in group.to_dict("records"):
        values = [fmt(row[k+"_mean"])+" ± "+fmt(row[k+"_sd"]) if row["complete_three_seed_group"] else
                  "未拟合" if row["n_evaluated"] == 0 else "未完整" for k in RMSES]
        lines.append(f"|{row['policy']}|{row['arm']}|{row['n_evaluated']}/3|"+"|".join(values)+"|")
    lines += ["", "单位μg·m⁻³。高值为当日观测>75；普通日≤75；消散转折为昨日>75且今日≤75，"
              "是普通日的子集。均值±样本SD只在完整3seed时计算；3seed共享相同日期，SD不是独立样本置信区间。", "",
              "## 全部seed", "", "|seed|臂|规则|epoch|整体|高值|普通日|转折|>150 RMSE|真实最高日预测|真实峰日幅度RMSE|未检出事件|匹配峰时绝对误差和／天|",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in metrics.sort_values(["policy", "seed", "arm"]).to_dict("records"):
        lines.append(f"|{row['seed']}|{row['arm']}|{row['policy']}|{int(row.get('epoch',row.get('epochs')))}|"+
                     "|".join(fmt(row[k]) for k in (*RMSES, "rmse_gt150", "peak_prediction", *EVENTS))+"|")
    new_rows = metrics.loc[metrics.arm.isin(NEW_ARMS)&metrics.policy.eq("selected")]
    if len(new_rows):
        lines += ["", "以下保留每一条已完成的新预测，不只挑选有利结果；这些单seed差值不能代表完整方法收益。", "",
                  "|新预测|Δ整体RMSE|Δ高值RMSE|Δ普通日RMSE|Δ转折RMSE|Δ>150 RMSE|Δ真实最高日预测|", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in new_rows.sort_values(["seed","arm"]).to_dict("records"):
            base = metrics.loc[metrics.seed.eq(row["seed"])&metrics.arm.eq("A")&metrics.policy.eq("selected")].iloc[0]
            lines.append(f"|{row['arm']} seed{row['seed']}−同seed A|"+"|".join(fmt(row[k]-base[k],4) for k in (*RMSES,"rmse_gt150","peak_prediction"))+"|")
        for row in new_rows.sort_values(["seed","arm"]).to_dict("records"):
            base = metrics.loc[metrics.seed.eq(row["seed"])&metrics.arm.eq("A")&metrics.policy.eq("selected")].iloc[0]
            if row["rmse_clean"] > base.rmse_clean:
                lines += ["", f"{row['arm']} seed{row['seed']}的普通日RMSE由{base.rmse_clean:.4f}升至"
                          f"{row['rmse_clean']:.4f}（+{100*(row['rmse_clean']/base.rmse_clean-1):.2f}%）。"
                          "即使高值或整体误差下降，也没有同时满足普通日不恶化的要求，不能称为总体方法成立。"]
            lines += ["", f"该seed观测>150共{int(row['n_gt150'])}天，RMSE由{base.rmse_gt150:.4f}变为{row['rmse_gt150']:.4f}；"
                      f"真实最高日{row['peak_date']}观测{row['peak_observed']:.1f}，同日预测由{base.peak_prediction:.4f}变为{row['peak_prediction']:.4f}。"
                      "观测>75这一整体分组的改善不代表极端浓度或最高污染峰同步改善。"]
    lines += ["", "逐日预测重新计算全部误差，逐事件表核对所有真实连续高值过程（包含未检出过程）。"
              "峰时匹配误差必须与未检出事件数一起看，不能删除漏检后单独宣称滞后改善。", "",
              "## 主要候选Q1的七项筛选", "", "每个seed均要求高值RMSE与真实峰日幅度RMSE下降，"
              "整体／普通日／消散转折RMSE不增加，未检出事件数与匹配峰时绝对误差和不增加。", "",
              "|seed|Q1完整资格与预测|七项全部满足|", "|---:|---|---|"]
    for row in gate.to_dict("records"):
        lines.append(f"|{row['seed']}|{'是' if row['qualified'] else '否'}|"+
                     ("未评估" if not row["qualified"] else "是" if row["passed"] else "否")+"|")
    if not gate.qualified.all():
        lines += ["", f"Q1仅{int(gate.qualified.sum())}/3个seed具备完整预测对照，尚不能判断完整组合是否跨seed改善预测。"
                  "本轮未满足预先冻结的完整通过条件。"]
    elif not gate.passed.all():
        lines += ["", f"Q1完整筛选通过{int(gate.passed.sum())}/3个seed，尚未得到跨seed兼顾高值、普通日和峰时的稳定收益。"]
    else:
        lines += ["", "Q1在本次内部筛选3/3个seed满足七项条件；仍只是内部候选，需事先冻结后再独立复核。"]
    lines += ["", "P0未完成预测时，P1−P0、Q0−P0及差中差没有可计算的完整预测对照；"
              "不能用不完整结果作因果或显著性解释。完整配对差值保存在matched_contrasts_per_seed.csv。", "",
              "## 范围", "", "拟合数值截至2021-02-21，隔7天，内部留出为2021-03-01至2022-02-28共365天。"
              "同一留出用于选轮次与筛选候选，属于探索性内部结果，不是独立测试。"
              "当前输入含当日环境和截至前日的实测PM历史，任务是当日估计，不能视为提前一天自由递推预报。", "",
              "保留用户指定的最终插补数据，未重拟合上游CTGAN，无法认证其独立性。"
              "本轮是专利路线的明确扩展：强制扩充研究臂、固定26特征及统一非负MSE预测器；"
              "不是专利原始B触发与全流程的严格复现。未自动采用方法，未启动外层实验。", "",
              "本报告仅读取冻结结果CSV/JSON并核对代码哈希：新增拟合、模型加载、生成器前向、优化器更新及源数据数值读取均为0。"]
    (report / "完整结果.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--refresh-metric-figure-only", action="store_true",
                   help="Keep the already reviewed figures unchanged; redraw Fig04 only, then refresh all checks/hashes.")
    args = p.parse_args()
    out = args.output.resolve()
    for name in (Path(__file__).name, "report_epl_mlp_20261017.py", "report_seasonal_pilot_20261017.py"):
        track(ROOT / name)
    completion = read(out / "run_complete.json")
    if not completion.get("completed"):
        raise ValueError("Wait for all frozen terminal states, including failures.")
    protocol = read(out / "protocol_before_training.json")["protocol"]
    if protocol["primary_candidate"] != "Q1" or protocol["GAN"]["history_gradient_ratio"] != .1:
        raise ValueError("The frozen primary design changed.")
    generation = normalise(csv(out / "generation_summary.csv"))
    fits = normalise(csv(out / "fit_inventory.csv"))
    metrics = normalise(csv(out / "validation_metrics.csv"))
    expected = {(kind, seed, arm) for kind, arms in (("GAN", GAN_ARMS), ("MLP", ARMS)) for seed in SEEDS for arm in arms}
    if len(fits) != len(expected) or set(fits[["fit_type", "seed", "arm"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("Every planned/reused fit needs one terminal inventory row.")
    if (fits.actual_new_fits < 0).any():
        raise ValueError("Invalid actual fit count.")
    counts = fits.groupby("fit_type").actual_new_fits.sum().to_dict()
    if int(counts["GAN"]) != 9 or int(counts["MLP"]) != int(completion["actual_new_MLP_fits"]):
        raise ValueError("Actual fit accounting disagreement.")
    if fits.loc[fits.arm.isin(("A", "B", "P0")), "actual_new_fits"].sum() != 0:
        raise ValueError("A reused reference cannot count as a new fit.")
    gan_fit_status = fits.loc[fits.fit_type.eq("GAN"), ["seed", "arm", "status", "error"]].rename(
        columns={"status": "GAN_status", "error": "GAN_error"})
    generation = generation.merge(gan_fit_status, on=["seed", "arm"], how="left", validate="one_to_one")
    qualified = qualification(generation)
    actual_candidates = candidate_counts(generation)
    accounting = read(out / "candidate_accounting_correction.json")
    recovery = read(out / "postfit_completion_log_recovery.json")
    if (not accounting.get("verified") or accounting["actual_new_candidates"] != actual_candidates["actual_new_raw_candidates"]
            or accounting["actual_reused_candidates"] != actual_candidates["reused_raw_candidates"]
            or accounting["new_GAN_complete"] != int(fits.loc[fits.fit_type.eq("GAN") & fits.actual_new_fits.gt(0), "status"].eq("completed").sum())
            or accounting["receipt_network_fits"] != 0 or accounting["receipt_optimizer_steps"] != 0):
        raise ValueError("Supplemental actual candidate accounting disagrees with saved outcomes.")
    if (not recovery.get("verified") or recovery["completion_json_sha256"] != sha(out / "run_complete.json")
            or recovery["real_network_fits"] != 0 or recovery["optimizer_updates"] != 0
            or recovery["training_sources_modified"] or recovery["checkpoints_modified"] or recovery["predictions_modified"]):
        raise ValueError("The post-fit journal recovery must preserve all training and prediction outcomes.")
    for row in metrics.to_dict("records"):
        if not qualified[int(row["seed"]), row["arm"]]:
            raise ValueError("An unqualified pool must not have a predictor result.")
    metrics, frames, checks = predictions(out, metrics)
    for seed in SEEDS:
        for arm in ARMS:
            keys = {(seed, arm, policy) in frames for policy in POLICIES}
            if len(keys) != 1:
                raise ValueError("Both selected/fixed200 outcomes are required for each trajectory.")
    saved_checks.read_csv = csv
    choices = saved_checks.verify_epoch_decisions(metrics)
    events = normalise(csv(out / "event_metrics.csv"))
    event_checks = saved_checks.verify_event_table(events, metrics, frames)
    group = summaries(metrics, qualified)
    pairs, paired = contrasts(metrics, qualified)
    gate = screening(read(out / "screening_decision.json"), metrics, qualified)
    report = out / "report"
    report.mkdir(exist_ok=True)
    tables = {"validation_per_seed.csv": metrics, "generation_summary.csv": generation,
              "actual_fit_inventory.csv": fits, "group_mean_sd.csv": group,
              "matched_contrasts_per_seed.csv": pairs, "matched_contrasts_mean_sd.csv": paired,
              "prediction_metric_recomputation.csv": checks, "epoch_selection_recomputation.csv": choices,
              "event_metrics.csv": events, "event_metric_recomputation.csv": event_checks,
              "screening_decision_recomputation.csv": gate}
    for name, frame in tables.items():
        frame.to_csv(report / name, index=False, encoding="utf-8-sig")
    if args.refresh_metric_figure_only:
        existing_paths = sorted(str(f) for f in (report / "figures").iterdir() if f.suffix in (".png", ".svg"))
        retained_hashes = {str(f): sha(f) for f in map(Path, existing_paths) if not f.name.startswith("Fig04_")}
        refreshed = metric_figure(report, metrics, group)
        for path, digest in retained_hashes.items():
            if sha(path) != digest:
                raise ValueError("A previously reviewed figure changed during the Fig04-only refresh.")
        paths = existing_paths
        if set(refreshed) != {p for p in paths if Path(p).name.startswith("Fig04_")}:
            raise ValueError("The metric-only refresh may not change the figure inventory.")
    else:
        paths = figures(report, metrics, frames, group, generation, qualified)
    markdown(report, completion, metrics, group, generation, fits, paired, gate)
    for path, digest in HASHES.items():
        if sha(path) != digest:
            raise ValueError(f"Frozen report input changed: {path}")
    receipt = dict(verified=True, actual_new_fits=0, models_loaded=0, GAN_forward_calls=0,
                   optimizer_updates=0, raw_data_files_read=0,
                   experiment_actual_new_fits={str(k): int(v) for k, v in counts.items()},
                   actual_candidate_accounting=actual_candidates,
                   run_complete_new_candidates_is_planned_budget=True,
                   supplemental_candidate_accounting_verified=True,
                   postfit_log_recovery_preserved_training_and_predictions=True,
                   reused_GAN_fits=int(completion["reused_GAN_fits"]),
                   reused_MLP_fits=int(completion["reused_MLP_fits"]),
                   prediction_files_checked=len(frames), event_metric_rows=len(events),
                   maximum_prediction_metric_error=float(checks.maximum_metric_error.max()),
                   complete_group_means_only=True, primary_policy="selected", primary_candidate="Q1",
                   fixed_plot_seed=42, inner_screening_dates=["2021-03-01", "2022-02-28"],
                   full_seven_part_screening_pass_count=int(gate.passed.sum()),
                   additional_plots_show_every_completed_new_predictor=[dict(seed=seed, arm=arm) for seed in SEEDS for arm in NEW_ARMS if (seed,arm,"selected") in frames],
                   same_inner_dates_for_epoch_selection_and_candidate_screening=True,
                   independent_test_claim=False, input_sha256=HASHES, figure_paths=paths,
                   output_sha256={str(f): sha(f) for f in report.rglob("*") if f.is_file() and f.name != "report_integrity_audit.json"})
    dump(report / "report_integrity_audit.json", receipt)
    print(json.dumps({k: receipt[k] for k in ("verified", "actual_new_fits", "experiment_actual_new_fits", "prediction_files_checked", "event_metric_rows")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
