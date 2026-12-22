"""No-fit review of three historical peaks and the disputed 2019-09-21 target."""
from pathlib import Path
import hashlib
import io
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "diagnostics/second_peak_review_20261020"
OLD = ROOT / "outputs/oof_spatial_correction_20261019"
NEW = ROOT / "outputs/patent_regional_bridge_20261020"
PREFIX = ROOT / "data/multicity_training_prefix_20261018"
ARCHIVE = ROOT / "outputs/copollutant_information_20261020"
CAP = "2021-02-21"
PEAKS = ["2018-12-01", "2019-09-21", "2021-01-05"]
SEEDS = [42, 2026, 3407]
CITIES = ["长沙", "湘潭", "株洲"]
HASHES = {}


def source(path):
    path = Path(path)
    HASHES[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def read_csv(path):
    return pd.read_csv(source(path), float_precision="round_trip")


def read_json(path):
    return json.loads(source(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False), encoding="utf-8")


def save_csv(name, frame):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def make_review():
    if OUT.exists():
        prior_scope = json.loads((OUT / "review_scope.json").read_text(encoding="utf-8"))
        assert prior_scope["fixed_user_selected_peak_dates"] == PEAKS
        assert prior_scope["new_model_fits"] == 0
    OUT.mkdir(parents=True, exist_ok=True)
    dump(OUT / "review_scope.json", {
        "purpose": "Correct historical progress attribution and diagnose 2019-09-21",
        "numeric_cap": CAP,
        "fixed_user_selected_peak_dates": PEAKS,
        "seeds": SEEDS,
        "new_model_fits": 0,
        "targets_replaced": 0,
        "outer_test_access": False,
        "model_input_changes": False,
        "scope_fixed_before_script_analysis": True,
        "exploratory_checks_already_inspected": [
            "historical prediction and event records",
            "2019-09-20..23 archive PM2.5 and PM2.5_24h",
            "government September 2019 monthly bulletin and HJ633-2012"],
        "original_daily_window": "Unverified; 06..next05 is a prior diagnostic hypothesis",
        "external_archive_role": "Forensic evidence only; never fed to historical models",
        "monthly_bulletin_role": "Conditional contradiction if same city/day aggregation; not a replacement target",
        "error_contribution": "Decomposition of unchanged full scores, not exclusion or corrected accuracy",
        "historical_folds_repeatedly_used": True,
        "physics": "Keep archived patent GAN and DI/RI soft constraints unchanged; RI=NO2+MDA8 is a proxy",
    })
    source(__file__)
    cities = {}
    for city in CITIES:
        frame = read_csv(PREFIX / f"{city}.csv")
        assert frame.Date.max() <= CAP and frame.Date.is_unique
        assert frame.Date.tolist() == pd.date_range("2015-03-01", CAP).strftime("%Y-%m-%d").tolist()
        frame = frame.set_index("Date")
        frame["WS"] = np.hypot(frame.U10, frame.V10)
        frame["DI"] = frame.WS * frame.BLH
        frame["RI_proxy"] = frame.NO2 + frame.MDA8
        cities[city] = frame
    y = cities["长沙"].PM25
    old = read_csv(OLD / "all_daily_predictions.csv")
    old = old[old.arm.eq("C_oof_simplex")].copy()
    new_all = read_csv(NEW / "predictions.csv")
    new = new_all[new_all.arm.eq("G_on")].copy()
    old_event = read_csv(OLD / "event_metrics.csv")
    new_event = read_csv(NEW / "evaluation/event_metrics.csv")
    qualifications = read_json(NEW / "all_qualifications.json")
    for frame in [old, new_all]:
        assert frame.date.max() <= CAP
    for frame in [old, new]:
        assert sorted(frame.seed.unique()) == SEEDS
        assert frame.groupby("seed").size().eq(1089).all()
        assert not frame.duplicated(["date", "seed"]).any()
    assert old[["date", "seed"]].sort_values(["date", "seed"]).reset_index(drop=True).equals(
        new[["date", "seed"]].sort_values(["date", "seed"]).reset_index(drop=True))
    np.testing.assert_allclose(old.observed_pm25, y.loc[old.date].to_numpy(), rtol=0, atol=1e-10)
    rows = []
    for name, frame, events, arm in [
        ("已有空间模型 C", old, old_event, "C_oof_simplex"),
        ("本轮区域条件GAN G_on", new, new_event, "G_on"),
    ]:
        for peak in PEAKS:
            for seed in SEEDS:
                p = frame[frame.date.eq(peak) & frame.seed.eq(seed)].iloc[0]
                e = events[events.arm.eq(arm) & events.seed.eq(seed) &
                           events.observed_peak_date.eq(peak)].iloc[0]
                window = frame[frame.seed.eq(seed) & frame.date.between(
                    str(pd.Timestamp(peak).date() - pd.Timedelta(days=3)),
                    str(pd.Timestamp(peak).date() + pd.Timedelta(days=3)))]
                local_max = window.loc[window.predicted_pm25.idxmax()]
                rows.append(dict(model=name, peak=peak, seed=seed, reference=y.loc[peak],
                                 predicted=p.predicted_pm25,
                                 absolute_error=abs(p.predicted_pm25-y.loc[peak]),
                                 event_matched=bool(e.matched),
                                 event_peak_date=e.predicted_peak_date,
                                 event_offset_days=e.peak_offset_days,
                                 local_7day_argmax=local_max.date,
                                 local_7day_max=local_max.predicted_pm25))
    history = pd.DataFrame(rows)
    save_csv("三个峰_历史与本轮_逐seed.csv", history)
    summary = history.groupby(["peak", "model"]).agg(
        reference=("reference", "first"), mean_prediction=("predicted", "mean"),
        min_prediction=("predicted", "min"), max_prediction=("predicted", "max"),
        mean_absolute_peak_error=("absolute_error", "mean"),
        matched_seed_count=("event_matched", "sum")).reset_index()
    save_csv("三个峰_历史与本轮_汇总.csv", summary)
    assert history[history.peak.isin([PEAKS[0], PEAKS[2]])].event_offset_days.eq(0).all()
    assert not history[history.peak.eq(PEAKS[1])].event_matched.any()

    context = []
    for city, frame in cities.items():
        q = frame.loc["2019-09-18":"2019-09-24",
                      ["PM25", "NO2", "MDA8", "BLH", "RH", "WS", "DI", "RI_proxy"]].copy()
        q.insert(0, "city", city)
        context.append(q.reset_index())
    context = pd.concat(context, ignore_index=True)
    save_csv("三城_第二峰前后7日.csv", context)
    region = (cities["湘潭"].PM25.clip(lower=0) + cities["株洲"].PM25.clip(lower=0)) / 2
    residual = y-region
    peak = PEAKS[1]
    decomposition = []
    for seed in SEEDS:
        before = new_all[new_all.date.eq(peak) & new_all.seed.eq(seed) &
                         new_all.arm.eq("N22_residual")].predicted_pm25.item()
        after = new[new.date.eq(peak) & new.seed.eq(seed)].predicted_pm25.item()
        qual = next(q for q in qualifications
                    if str(q["fold"]) == "2019" and q["seed"] == seed and q["route"] == "on")
        decomposition.append(dict(seed=seed, reference=y.loc[peak], neighbor_mean=region.loc[peak],
                                  required_residual=residual.loc[peak], predicted_residual=after-region.loc[peak],
                                  prediction=after, no_GAN_prediction=before, GAN_delta=after-before,
                                  GAN_qualified=qual["qualified"], admitted_rows=qual["admitted_rows"],
                                  generated_rows=qual["n_generated"], requested_rows=qual["n_requested"]))
    decomposition = pd.DataFrame(decomposition)
    save_csv("第二峰_预测分解与GAN资格.csv", decomposition)
    for row in decomposition.itertuples():
        if not row.GAN_qualified:
            assert row.GAN_delta == 0 and row.admitted_rows == 0
    with np.load(source(NEW / "fold_2019/training_bundle.npz"), allow_pickle=False) as bundle:
        train = pd.Series(bundle["raw"][:, 0] - bundle["regions"].mean(axis=1))
    support = dict(n=int(len(train)), residual_max=float(train.max()),
                   n_gt25=int((train>25).sum()), n_gt50=int((train>50).sum()),
                   required_residual=float(residual.loc[peak]))
    dump(OUT / "2019训练局地差值支持.json", support)
    source(NEW / "report/各训练前缀_局地偏差支持.csv")

    # All full-sample error is retained. Quantify the share due to the selected date.
    error_rows = []
    for name, frame in [("已有空间模型 C", old), ("本轮区域条件GAN G_on", new)]:
        for seed, p in frame.groupby("seed"):
            ref = y.loc[p.date].to_numpy()
            sq = (p.predicted_pm25.to_numpy()-ref)**2
            selected = p.date.eq(peak).to_numpy()
            high = ref > 75
            for group, mask in [("全部1089日", np.ones(len(p), bool)),
                                ("2019历史折", p.fold.eq(2019).to_numpy()),
                                ("全部高值日", high)]:
                error_rows.append(dict(model=name, seed=int(seed), group=group, n=int(mask.sum()),
                                       full_rmse=float(np.sqrt(sq[mask].mean())),
                                       full_sse=float(sq[mask].sum()),
                                       selected_day_sse=float(sq[selected].sum()),
                                       selected_day_sse_fraction=float(sq[selected].sum()/sq[mask].sum())))
    error_rows = pd.DataFrame(error_rows)
    save_csv("第二峰_在完整误差中的占比.csv", error_rows)
    error_summary = error_rows.groupby(["model", "group"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    save_csv("第二峰_误差占比_三seed均值.csv", error_summary)
    daily_window = []
    for name, frame in [("已有空间模型 C", old), ("本轮区域条件GAN G_on", new)]:
        q = frame[frame.date.between("2019-09-18", "2019-09-24")].copy()
        q["reference"] = y.loc[q.date].to_numpy()
        q["model"] = name
        daily_window.append(q[["date", "seed", "model", "reference", "predicted_pm25"]])
    save_csv("第二峰_预测前后7日.csv", pd.concat(daily_window, ignore_index=True))

    # Existing bytes, including the previously unexamined 24-hour fields.
    archive_rows = []
    entries = read_json(ARCHIVE / "download_manifest.json")
    for entry in entries:
        if not "2019-09-18" <= entry["date"] <= "2019-09-24":
            continue
        assert entry["date"] <= CAP and entry["parsed"]
        path = Path(entry["reused_path"]) if entry.get("reused_path") else (
            ARCHIVE / "raw" / f"china_cities_{entry['date'].replace('-', '')}.csv")
        content = source(path).read_bytes()
        assert hashlib.sha256(content).hexdigest() == entry["sha256"]
        frame = pd.read_csv(io.BytesIO(content), usecols=["date", "hour", "type"] + CITIES)
        assert frame.date.astype(str).eq(entry["date"].replace("-", "")).all()
        frame = frame[frame.type.isin(["PM2.5", "PM2.5_24h", "PM10", "PM10_24h", "NO2", "NO2_24h"])]
        frame = frame[["date", "hour", "type"] + CITIES]
        assert not frame.duplicated(["hour", "type"]).any()
        for row in frame.itertuples(index=False, name=None):
            _, hour, pol, *vals = row
            for city, value in zip(CITIES, vals):
                archive_rows.append(dict(date=entry["date"], hour=int(hour), pollutant=pol,
                                         city=city, value=value, path=str(path)))
    archive = pd.DataFrame(archive_rows)
    save_csv("三城_小时及24小时档案.csv", archive)
    source_stats = []
    for (date, city, pollutant), q in archive.groupby(["date", "city", "pollutant"]):
        q = q[q.value.notna() & q.value.ge(0)]
        source_stats.append(dict(date=date, city=city, pollutant=pollutant,
                                 n_available=len(q), available_hours=",".join(map(str, sorted(q.hour))),
                                 mean_available=q.value.mean(), min_available=q.value.min(),
                                 max_available=q.value.max()))
    stats = pd.DataFrame(source_stats)
    save_csv("三城_档案覆盖与范围.csv", stats)
    known = archive[(archive.date.eq(peak)) & archive.city.eq("长沙") & archive.pollutant.eq("PM2.5")]
    assert sorted(known.hour) == [0, 1, 2, 3, 16]
    assert known.sort_values("hour").value.tolist() == [25, 34, 45, 48, 19]
    counterfactual_missing = float((24*y.loc[peak]-known.value.sum())/(24-len(known)))
    dump(OUT / "来源矛盾及适用前提.json", {
        "original_reference": float(y.loc[peak]),
        "archive_observed_hours": sorted(known.hour.tolist()),
        "archive_five_hour_mean_not_daily_truth": float(known.value.mean()),
        "required_missing19hour_mean_if_equal24hour_arithmetic": counterfactual_missing,
        "original_window_unverified": True,
        "government_bulletin": "2019-09, Hunan 14 prefecture cities, zero heavy-or-worse days",
        "conditional_PM25_IAQI_under_2012_standard": float(200+(y.loc[peak]-150)),
        "classification_condition": "Only if target is the same city aggregation and natural-day daily concentration",
        "current_judgement": "High-priority target/provenance conflict; exact true daily concentration and cause still unverified",
        "not_proven": ["CTGAN caused this value", "archive missingness equals monitor missingness",
                       "34.2 is the true daily target", "196.04 can be deleted or overwritten",
                       "same-day model peak failure is solved"],
    })

    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"],
        "axes.unicode_minus": False, "font.size": 10,
        "axes.linewidth": .8, "xtick.direction": "in", "ytick.direction": "in",
        "savefig.dpi": 240, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), sharey=True)
    for i, (ax, date) in enumerate(zip(axes, PEAKS)):
        center = pd.Timestamp(date)
        start, end = (center-pd.Timedelta(days=5)).strftime("%Y-%m-%d"), (center+pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        q = y.loc[start:end]
        ax.plot(pd.to_datetime(q.index), q, "-o", color=".15", lw=1.5, ms=2.8, label="原表参考值")
        for frame, color, label, ls in [(old, "#306b9a", "此前空间模型 C", "--"),
                                        (new, "#bc663c", "本轮区域条件GAN", "-")]:
            q = frame[frame.date.between(start, end)].groupby("date").predicted_pm25.agg(["mean", "min", "max"])
            d = pd.to_datetime(q.index)
            ax.fill_between(d, q["min"], q["max"], color=color, alpha=.13, linewidth=0)
            ax.plot(d, q["mean"], ls, color=color, lw=1.25, label=label)
        ax.axvline(center, color=".65", ls=":", lw=.8, zorder=0)
        ax.set_title(f"({chr(97+i)}) {date}", loc="left", fontsize=11)
        ax.set_ylim(0, 310)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_xlabel("日期")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(.04, .91, ["此前已对齐", "仍然漏估", "此前已对齐"][i],
                transform=ax.transAxes, va="top")
    axes[0].set_ylabel("PM₂.₅ / (μg·m⁻³)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, .025))
    fig.text(.5, .005, "曲线为3个seed均值；阴影为seed范围，非置信区间。原表参考值尚未全部核实。", ha="center", fontsize=9)
    fig.subplots_adjust(left=.065, right=.99, top=.90, bottom=.25, wspace=.15)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"三个峰_历史与本轮.{ext}")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    ax = axes[0]
    for city, color, marker in [("长沙", ".15", "o"), ("湘潭", "#3c8656", "s"), ("株洲", "#905d97", "^")]:
        q = cities[city].loc["2019-09-18":"2019-09-24", "PM25"]
        ax.plot(pd.to_datetime(q.index), q, marker=marker, ms=3, lw=1.15, color=color, label=city)
    ax.set_title("(a) 原表中的三城日值", loc="left")
    ax.set_ylim(0, 220)
    ax.set_ylabel("PM₂.₅ / (μg·m⁻³)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.set_xlabel("2019年日期")
    for ax, pol, label in zip(axes[1:], ["PM2.5", "PM2.5_24h"],
                              ["(b) 长沙档案：1小时值", "(c) 长沙档案：24小时字段"]):
        q = archive[archive.city.eq("长沙") & archive.pollutant.eq(pol)].copy()
        q["time"] = pd.to_datetime(q.date)+pd.to_timedelta(q.hour, unit="h")
        q = q.set_index("time").value.reindex(pd.date_range("2019-09-20", "2019-09-23 23:00", freq="h"))
        # NaN hours remain breaks; never connect or impute missing segments.
        ax.plot(q.index, q, "-o", lw=.85, ms=2.2, color="#306b9a")
        ax.axhline(y.loc[peak], color=".45", lw=.8, ls="--")
        ax.text(.03, .80, "原表9/21日值：196.04\n（日均窗口未核实）", transform=ax.transAxes,
                va="top", fontsize=8.5, color=".3")
        ax.set_title(label, loc="left")
        ax.set_ylim(0, 220)
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        ax.set_xlabel("档案记录时间")
        ax.axvspan(pd.Timestamp("2019-09-21"), pd.Timestamp("2019-09-22"), color=".5", alpha=.07)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.5, .025, "断线表示档案缺时；小时值与24小时字段不是同一统计量，也不是原表日值的替代真值。", ha="center", fontsize=9)
    fig.subplots_adjust(left=.065, right=.99, top=.90, bottom=.23, wspace=.22)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"第二峰_三城与档案证据.{ext}")
    plt.close(fig)

    report(history, summary, context, decomposition, error_summary, support, counterfactual_missing)
    for path, digest in HASHES.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    dump(OUT / "source_hashes.json", HASHES)
    dump(OUT / "verification.json", {
        "passed": True, "new_fits": 0, "original_targets_changed": 0,
        "historical_inputs_and_results_hashes_unchanged": len(HASHES),
        "all_models_same_1089_dates_three_seeds": True,
        "old_first_and_third_event_offsets_all_zero": True,
        "both_old_and_new_second_event_missed_all_seeds": True,
        "unqualified_GAN_groups_exactly_equal_noGAN": True,
        "archive_hours_and_hashes_verified": True,
        "numeric_cap": CAP, "outer_test_read": False,
    })
    print(summary.to_string(index=False))
    print(error_summary.to_string(index=False))
    print(json.dumps(support, ensure_ascii=False))


def report(history, summary, context, decomp, errors, support, missing_mean):
    rows = []
    for peak in PEAKS:
        a = summary[summary.peak.eq(peak)]
        o, n = a[a.model.eq("已有空间模型 C")].iloc[0], a[a.model.eq("本轮区域条件GAN G_on")].iloc[0]
        rows.append(f"|{peak}|{o.reference:.2f}|{o.mean_prediction:.2f}|{n.mean_prediction:.2f}|"
                    f"{o.mean_absolute_peak_error:.2f} / {n.mean_absolute_peak_error:.2f}|"
                    f"{'此前及本轮各3次均对齐' if peak != PEAKS[1] else '此前及本轮各3次均漏报'}|")
    regional = decomp.neighbor_mean.iloc[0]
    prediction = decomp.prediction.mean()
    frac = errors[(errors.model.eq("已有空间模型 C")) & (errors.group.eq("全部1089日"))].selected_day_sse_fraction.item()
    table = context[context.Date.between("2019-09-20", "2019-09-22")].pivot(index="Date", columns="city", values="PM25")
    day_rows = [f"|{date}|{r['长沙']:.2f}|{r['湘潭']:.2f}|{r['株洲']:.2f}|" for date, r in table.iterrows()]
    text = f"""# 第二个峰专项复核：2019-09-21

第一、第三个峰此前已经对齐。上一轮把它们写成当前成果时，没有明确这是既有空间模型已达到的结果，造成了“这轮才修好”的误导。此次以历史保存的逐日预测和事件记录纠正，而不是重新训练。

|参考峰日期|原表值|旧空间模型均值|本轮区域条件GAN均值|逐seed绝对误差均值：旧/本轮|时间与事件状态|
|---|---:|---:|---:|---:|---|
{chr(10).join(rows)}

单位μg/m³；每组完整保留seed 42、2026、3407。旧模型与本轮特征和结构不同，此表不是GAN的纯消融。幅度误差须取逐seed绝对误差后平均，不能用均值相互抵消冒充提升。第一、第三峰的日期对齐不能再记为新进步；第二峰亦没有改善。

## 第二峰：幅度漏估，局部小峰已经在同一天

本轮9月20日预测均值32.49、9月21日{prediction:.2f}、9月22日34.48。各seed在前后7日的局部最大值均为9月21日，但幅度不足75，按既定事件规则全部漏报。不存在“196的预测峰移到22日”；全年最大预测在12月15日只是模型选中了另一个过程，不能解释为这次污染滞后85天。

|日期|长沙原表|湘潭原表|株洲原表|
|---|---:|---:|---:|
{chr(10).join(day_rows)}

这一天不是“仅长沙升高”：株洲也突然升高，湘潭反而下降。模型区域基线为(15.58+126.07)/2={regional:.2f}；要达到长沙原表196.04，需要局地差值+{decomp.required_residual.iloc[0]:.2f}，实际模型给出{decomp.predicted_residual.mean():+.2f}，合成{prediction:.2f}。

2019折此前训练的{support['n']}个7日窗口端点中，局地差值>25仅{support['n_gt25']}天、>50仅{support['n_gt50']}天，最大{support['residual_max']:.2f}。这解释了尾部支持薄弱，但不能证明事件真实，也不能证明模型没有改进空间。旧C为三个分量的凸组合，当日最大分量约70.82，单独调混合权重不可能达到196.04；本轮改为区域基线加残差后不再受该凸组合上界约束，仍然漏估，说明问题不只在混合权重。

2019折区域条件GAN三次中，seed 42和3407的生成集合没有完成合格配额，按既定规则整组回退到未扩充预测61.8758；只有2026实际用了合格扩充，峰日预测由61.8758变为61.2947，变化−0.5811。不能把这三次全部说成“GAN学到了第二峰”。不能为让单点追高而取消质量门槛。

## 数据来源：已存在的疑点与本次新增证据

1. 最终xlsx已经经过CTGAN插补及异常处理，缺少逐单元格来源标记，预处理脚本无法找回。196.0421584685尚未被证明是原始监测日均值。小数位多只是一项描述，不能单独判定它被插补。
2. 此前已有的公开城市小时档案在2019-09-21仅保留00、01、02、03、16时。长沙5个值依次为25、34、45、48、19，均值34.2；湘潭5时均值32.8，株洲21.8。这与原表三城分别196.04、15.58、126.07存在明显差异。档案缺失可能来自采集端，不能等同于监测站缺测。
3. **本次新增**读取相同档案原先未用于核查的PM2.5_24h字段：长沙9月21日5个发布值为32、31、31、31、29；9月22日可用的16、17、18、19、20、21、23时为32、32、32、32、33、33、33。这里的24小时字段与1小时值来自同一档案，不能当成两套独立来源；它不是日标签的已确认替代值，缺失处不插线。
4. **本次新增**查到政府网站转载的湖南省生态环境厅2019年9月通报，记录14个市州当月没有重度及以上污染日。按当时HJ 633—2012表1、2，PM₂.₅日均150对应IAQI=200，250对应300。若196.04代表同一城市统计口径的日均浓度，则计算分指数约246.04、进位为247，AQI至少247，应属于重度污染。这与官方月报存在条件性冲突，构成比“模型预测不高”更强的来源疑点。它尚不能给出9月21日正确浓度；必须核对站点集合、日均窗口及质量审核口径。
5. 如果假设原表是00—23时24个小时的等权均值，则未见的19小时需均值{missing_mean:.2f}才能达到196.04。原表窗口未知，这只是带前提的反算，不是证明。前期已发现06时至次日05时的档案聚合与多数原表日值更接近，亦不能据此事后平移或宣称已找回原流程。

因此，第二峰目前最准确的标注是**“来源未核实、与外部记录存在冲突的高值参考标签；模型仍严重低估该标签”**，而非“确认存在但模型滞后一天的局地污染峰”。不能据此宣布标签一定错误、CTGAN一定制造了峰或模型预测即是真值。

## 专利核心如何保留，工作重点如何修正

AP、低频类GAN、DI/RI物理化学软约束的实验仍保留。但DI及NO₂+MDA8的协方差方向是统计软先验，不能认证某天的真实污染，也不能补出训练中没有可观测依据的125.22局地差值。RI含不同时间窗口的代理量，不是守恒方程。

下一步应先建立“原始监测来源—统一日均窗口—来源/缺失标记”的可核验输入与目标，再用同样的历史划分比较无扩充、GAN无约束和GAN有软约束。这里是重建实验依据，不是按照模型残差删异常：仅凭独立来源质量规则处理可用性，必须统一适用于所有日期、保存原表结果，并把不明来源标签另列。未取得足够来源证据前，本次没有替换、删除196.04，没有提高这个日期的专用权重，也没有训练新模型。

原表完整1089日仍保留，旧C的整体RMSE仍为8.31。本日占旧C完整1089日平方误差约{frac*100:.1f}%（逐seed占比后取平均），说明单点对总体指标影响较大；这不是删除此点后的新成绩，更不代表其他缺陷已解决。

## 来源与核验

- [城市档案字段与缺失说明](https://quotsoft.net/air/)：PM2.5与PM2.5_24h分别列出，缺时可能来自数据源或采集端。
- [湖南省2019年9月环境质量通报，鹤城区政府转载](https://www.hechengqu.gov.cn/hechengqu/c115841/201911/808a04d59ea3452a85ede491220c510d.shtml)。
- [HJ 633—2012原标准，表1、表2及5.1.5](https://www.mee.gov.cn/ywgz/fgbz/bz/bzwb/jcffbz/201203/W020250407406362045613.pdf)：仅用于解释2019记录；该标准已被2026版替代，不作为当前分级依据。
- 湖南省政府搜索索引还显示“2019年9月长沙市环境空气质量”列优1、良9、轻度18、中度2天，但原文直接访问失败，未把搜索摘要单独当作已核验的直接来源。

CSV包含全部三个seed的三个峰、第二峰前后7日、GAN实际准入、档案所有可用时次、完整误差分解。verification.json核对日期和哈希、旧峰对齐记录与GAN回退；这是本次诊断的一致性核验，不冒称重新独立重放全部模型。

全部数值不晚于2021-02-21；未读外层测试，未改历史数据、checkpoint或预测。历史折已经反复用于开发，属于探索性复核。
"""
    (OUT / "第二个峰专项复核.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    make_review()
