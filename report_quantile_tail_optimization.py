"""Read-only q75 tail report; fixed ablation stays distinct from adopted route."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import report_high_concentration_optimization as drawing

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/quantile_tail_optimization_20261014"
REPORT, FIGURES = OUT / "report", OUT / "report/figures"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
ARMS = ("real_only", "bootstrap", "parent_epoch100", "raw_transition")
OBJECTIVES = ("squared_error", "quantile_0p75", "training_selected")
KEYS = ("fold", "seed", "arm", "objective")
GROUPS = ("fold", "arm", "objective")
EXTRA = tuple(f"{name}_{tag}" for tag in ("pollution", "gt115", "gt150")
              for name in ("below_fraction", "above_fraction", "sign_imbalance", "median_error"))
METRICS = (*drawing.METRICS, *EXTRA)
MM, UNIT, HASHES = 1 / 25.4, "μg·m⁻³", {}
ARM_LABELS = {"real_only": "未增强", "bootstrap": "配额重采样", "parent_epoch100": "原方向GAN", "raw_transition": "原尺度时序GAN"}
OBJ_LABELS = {"squared_error": "平方损失", "quantile_0p75": "固定q=0.75", "training_selected": "训练内选定"}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    path = Path(path); HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")


def save(name, frame): frame.to_csv(REPORT / name, index=False, encoding="utf-8-sig")


def load_complete():
    if not (OUT / "experiment_complete.json").exists(): return None
    done = read_json(OUT / "experiment_complete.json")
    if not done.get("completed"): return None
    metrics, bins = read_csv(OUT / "validation_metrics.csv"), read_csv(OUT / "concentration_bin_metrics.csv")
    frozen = read_json(OUT / "inner_selection_frozen.json")
    inner = read_csv(OUT / "inner_metrics.csv")
    guards = read_csv(OUT / "inner_comparisons.csv")
    inner_done = read_json(OUT / "inner_complete.json")
    protocol = read_json(OUT / "protocol_before_fitting.json")["protocol"]
    fits = read_csv(OUT / "fit_counts.csv")
    pairings = read_json(OUT / "outer_pairing_audits.json")
    assert len(metrics) == done["prediction_rows"] == 108 and len(bins) == done["bin_rows"] == 540
    assert not metrics.duplicated(list(KEYS)).any() and not bins.duplicated([*KEYS, "bin_index"]).any()
    assert set(metrics.fold) == set(FOLDS) and set(metrics.seed) == set(SEEDS)
    assert set(metrics.arm) == set(ARMS) and set(metrics.objective) == set(OBJECTIVES)
    assert metrics.groupby(list(GROUPS)).seed.nunique().eq(3).all()
    assert np.isfinite(metrics[list(METRICS)]).all().all()
    pd.testing.assert_series_equal(bins.groupby(list(KEYS)).n.sum().sort_index(), metrics.set_index(list(KEYS)).n.sort_index(), check_names=False)
    assert done["new_GAN_fits"] == 0 and done["GAN_models_reused"] == 18
    assert done["new_outer_gate_fits"] == 0 and fits.new_gate_fits.eq(0).all()
    assert int(fits.new_quantile_regressor_fits.sum()) == done["new_outer_quantile_regressor_fits"]
    assert inner_done["new_regressor_fits"] == done["new_inner_regressor_fits"]
    assert inner_done["new_real_only_gate_fits"] == done["new_inner_real_only_gate_fits"]
    assert not done["old_test_scored"] and done["existing_validation_is_exploratory"] and not done["old_incumbents_replaced"]
    assert frozen["original_spec_fixed"] and frozen["only_real_data_used"] and frozen["no_outer_data_used"]
    assert frozen["no_quantile_search"] and frozen["B_or_outer_never_reselect"] and protocol["fixed_quantile"] == .75
    assert protocol["synthetic_weight"] == .25 and protocol["altered_parameter_names"] == ["loss", "quantile"]
    for fold in FOLDS:
        selected = frozen["decisions"][fold]["selected_objective"]
        assert metrics.loc[metrics.fold.eq(fold)].selected_objective.eq(selected).all()
        assert selected in OBJECTIVES[:2]
        g = guards.loc[guards.fold.eq(fold)]
        assert len(g) == 2 and bool(g.guard_passed.all()) == frozen["decisions"][fold]["all_inner_guards_passed"]
    assert len(pairings) == 36
    for r in pairings:
        assert sha(Path(r["source"]) / "predictor.joblib") == r["source_model_sha256"]
        assert r["helper_audit"]["changed_params"] == ["loss", "quantile"]
        assert r["synthetic_per_row_weight"] == .25
        assert r["real_weight_total"] == r["n_real"] or np.isclose(r["real_weight_total"], r["n_real"])
    return metrics, bins, frozen, inner, guards, done, pd.DataFrame(pairings)


def aggregate(metrics, pairings):
    hashes = []
    for row in metrics.itertuples():
        p = pairings.loc[pairings.fold.eq(row.fold) & pairings.seed.eq(row.seed) & pairings.arm.eq(row.arm)].iloc[0]
        selected = row.selected_objective if row.objective == "training_selected" else row.objective
        hashes.append(p.q75_tail_hash if selected == "quantile_0p75" else p.mse_tail_hash)
    work = metrics.assign(independent_tail_hash=hashes)
    specs = {"saved_seed_slots": ("seed", "nunique"), "independent_tail_models": ("independent_tail_hash", "nunique")}
    for count in drawing.COUNTS: specs[count] = (count, "first")
    for field in METRICS: specs[field + "_mean"], specs[field + "_sd"] = (field, "mean"), (field, "std")
    summary = work.groupby(list(GROUPS), as_index=False, sort=False).agg(**specs)
    assert len(summary) == 36
    assert summary.loc[summary.arm.eq("real_only")].independent_tail_models.eq(1).all()
    save("all_three_seed_slots_mean_sd.csv", summary)
    save("validation_per_seed.csv", work)
    save("outer_pairing_audits_table.csv", pairings.drop(columns="helper_audit"))
    return summary


def pair_compare(metrics, before, after, contrast, key_fields):
    m = after.merge(before, on=key_fields, suffixes=("_after", "_before"), validate="one_to_one")
    rows = []
    for r in m.to_dict("records"):
        out = {"contrast": contrast, **{k: r[k] for k in key_fields}}
        for field in METRICS:
            a, b = r[field + "_after"], r[field + "_before"]
            out[field + "_before"], out[field + "_after"] = b, a
            out[field + "_difference"] = a - b
            if field.startswith(("rmse", "mae")): out[field + "_change_pct"] = 100 * (a / b - 1)
            if field.startswith("bias"): out[field + "_absolute_bias_change_pct"] = 100 * (abs(a) / max(abs(b), 1e-8) - 1)
        rows.append(out)
    return pd.DataFrame(rows)


def summarize_pairs(data, groups):
    specs = {"saved_seed_slots": ("seed", "nunique")}
    for field in data:
        if field.endswith(("_difference", "_change_pct")): specs[field + "_mean"], specs[field + "_sd"] = (field, "mean"), (field, "std")
    result = data.groupby(groups, as_index=False, sort=False).agg(**specs)
    if "arm" in result: result["independent_training_repetitions"] = np.where(result.arm.eq("real_only"), 1, 3)
    return result


def contrasts(metrics):
    b = metrics.loc[metrics.objective.eq("squared_error")].drop(columns="objective")
    changes = []
    for objective in ("quantile_0p75", "training_selected"):
        a = metrics.loc[metrics.objective.eq(objective)].drop(columns="objective")
        changes.append(pair_compare(metrics, b, a, objective + "_vs_fixed_MSE", ["fold", "seed", "arm"]))
    changes = pd.concat(changes, ignore_index=True)
    summary = summarize_pairs(changes, ["contrast", "fold", "arm"])
    save("objective_contrasts_per_seed.csv", changes); save("objective_contrasts_mean_sd.csv", summary)
    arm_pairs = []
    for objective in OBJECTIVES:
        for arm in ("parent_epoch100", "raw_transition"):
            before = metrics.loc[metrics.objective.eq(objective) & metrics.arm.eq("bootstrap")].drop(columns="arm")
            after = metrics.loc[metrics.objective.eq(objective) & metrics.arm.eq(arm)].drop(columns="arm")
            arm_pairs.append(pair_compare(metrics, before, after, arm + "_vs_same_objective_bootstrap", ["fold", "seed", "objective"]))
    arms = pd.concat(arm_pairs, ignore_index=True)
    save("same_objective_GAN_bootstrap_contrasts_per_seed.csv", arms)
    save("same_objective_GAN_bootstrap_contrasts_mean_sd.csv", summarize_pairs(arms, ["contrast", "fold", "objective"]))
    return summary


def prediction_audit(metrics, frozen):
    predictions, canonical, peaks = {}, {}, []
    for row in metrics.itertuples():
        key = (row.fold, row.seed, row.arm, row.objective)
        path = OUT / f"fold_{row.fold}/seed_{row.seed}/{row.arm}/{row.objective}/predictions.csv"
        frame = read_csv(path)
        assert len(frame) == row.n and frame.date.is_unique
        observed = frame[["date", "observed_pm25"]]
        if row.fold in canonical: pd.testing.assert_frame_equal(observed, canonical[row.fold], check_exact=True)
        else: canonical[row.fold] = observed
        y, p = frame.observed_pm25.to_numpy(float), frame.predicted_pm25.to_numpy(float)
        e = p - y
        for tag, mask in [("all", np.ones(len(y), bool)), ("clean", y <= 75), ("pollution", y > 75), ("gt115", y > 115), ("gt150", y > 150)]:
            np.testing.assert_allclose(getattr(row, "rmse_"+tag), np.sqrt(np.mean(e[mask]**2)), rtol=1e-12, atol=1e-10)
            np.testing.assert_allclose(getattr(row, "bias_"+tag), e[mask].mean(), rtol=1e-12, atol=1e-10)
            if tag in ("pollution", "gt115", "gt150"):
                np.testing.assert_allclose(getattr(row, "below_fraction_"+tag), np.mean(e[mask]<0), rtol=0, atol=1e-15)
        predictions[key] = frame
        if row.fold == "main":
            c = frame.loc[frame.date.eq("2023-01-10")].iloc[0]
            assert c.observed_pm25 == 231.2
            peaks.append(dict(fold=row.fold, seed=row.seed, arm=row.arm, objective=row.objective,
                observed_pm25=c.observed_pm25, predicted_pm25=c.predicted_pm25, error=c.predicted_pm25-c.observed_pm25,
                base_prediction=c.base_prediction, tail_prediction=c.tail_prediction,
                gate_probability=c.gate_probability, mixing_fraction=c.mixing_fraction))
    for key, frame in predictions.items():
        fold, seed, arm, objective = key
        if objective == "training_selected":
            pd.testing.assert_frame_equal(frame, predictions[(fold, seed, arm, frozen["decisions"][fold]["selected_objective"])], check_exact=True)
        if objective == "quantile_0p75":
            old = predictions[(fold, seed, arm, "squared_error")]
            for column in ("base_prediction", "gate_probability", "mixing_fraction"):
                np.testing.assert_array_equal(frame[column], old[column])
        if arm == "real_only":
            pd.testing.assert_frame_equal(frame, predictions[(fold, 42, arm, objective)], check_exact=True)
    save("peak_20230110_all_seeds_and_arms.csv", pd.DataFrame(peaks))
    hashes = {f: hashlib.sha256(o.to_csv(index=False).encode()).hexdigest() for f, o in canonical.items()}
    return predictions, pd.DataFrame(peaks), hashes


def figure_comparison(summary):
    data = summary.loc[summary.arm.eq("parent_epoch100")].set_index(["objective", "fold"])
    fig, axes = plt.subplots(2, 2, figsize=(160*MM, 140*MM))
    fig.subplots_adjust(left=.13, right=.97, bottom=.105, top=.975, wspace=.34, hspace=.30)
    for i, (ax, field, ylabel) in enumerate(zip((axes[0,0], axes[0,1], axes[1,0]),
        ("rmse_pollution", "bias_pollution", "below_fraction_pollution"),
        ("PM₂.₅>75 RMSE/("+UNIT+")", "PM₂.₅>75平均偏差/("+UNIT+")", "PM₂.₅>75估计低于观测的比例"))):
        bounds = []
        for objective, marker, offset in [("squared_error", "o", -.075), ("quantile_0p75", "s", .075)]:
            part = data.loc[objective].loc[list(FOLDS)]
            y, sd = part[field+"_mean"].to_numpy(), part[field+"_sd"].to_numpy()
            ax.errorbar(np.arange(3)+offset, y, yerr=sd, fmt=marker, color="black", markerfacecolor="white",
                markersize=3.1, markeredgewidth=.5, capsize=1.4, capthick=.5, elinewidth=.5)
            bounds.extend(np.r_[y-sd,y+sd])
        if field.startswith("rmse"): ax.set_ylim(0, np.ceil(max(bounds)/10)*10+3)
        elif field.startswith("bias"):
            ax.set_ylim(np.floor(min(bounds)/10)*10-3, max(5,np.ceil(max(bounds)/10)*10+3)); ax.axhline(0, ls=(0,(4,3)), color="black", lw=.5)
        else: ax.set_ylim(0, 1.05)
        ax.set_xlim(-.4,2.4); ax.set_xticks(range(3),["主验证","2020","2021"]); ax.set_ylabel(ylabel,labelpad=3)
        ax.text(.035,.96,chr(97+i)+".",transform=ax.transAxes,va="top"); drawing.open_axes(ax)
    axes[1,1].set_axis_off()
    axes[1,1].legend(handles=[Line2D([],[],color="black",marker=m,linestyle="none",markerfacecolor="white",markersize=3.1,
        markeredgewidth=.5,label=OBJ_LABELS[o]) for o,m in [("squared_error","o"),("quantile_0p75","s")]],loc="center",labelspacing=.7)
    return fig


def figure_bins(bins):
    grouped = bins.loc[bins.fold.eq("main")].groupby(["arm","objective","bin_index"],as_index=False).agg(
        n=("n","first"),rmse_mean=("rmse","mean"),rmse_sd=("rmse","std"),bias_mean=("bias","mean"),bias_sd=("bias","std"),
        below_fraction_mean=("below_fraction","mean"),below_fraction_sd=("below_fraction","std"))
    save("main_concentration_bins_mean_sd.csv",grouped)
    cases=[("parent_epoch100","squared_error","原GAN·平方损失"),("parent_epoch100","quantile_0p75","原GAN·固定q75"),
           ("raw_transition","squared_error","时序GAN·平方损失"),("raw_transition","quantile_0p75","时序GAN·固定q75")]
    parts=[grouped.loc[grouped.arm.eq(a)&grouped.objective.eq(o)].sort_values("bin_index") for a,o,_ in cases]
    fig=plt.figure(figsize=(160*MM,159*MM)); axes=[fig.add_axes([.10,.55,.87,.435]),fig.add_axes([.10,.075,.87,.43])]
    markers,lines=("o","s","^","D"),("-","--",":","-.")
    for i,field in enumerate(("rmse","bias")):
        ax=axes[i];bounds=[]
        for part,case,marker,line,offset in zip(parts,cases,markers,lines,np.linspace(-.045,.045,4)):
            y,sd=part[field+"_mean"].to_numpy(),part[field+"_sd"].to_numpy();bounds.extend(np.r_[y-sd,y+sd])
            ax.errorbar(np.arange(5)+offset,y,yerr=sd,color="black",marker=marker,linestyle=line,lw=.65,markersize=3.,
                markerfacecolor="white",markeredgewidth=.5,capsize=1.3,capthick=.5,elinewidth=.5)
        ax.set_xlim(-.42,4.42);ax.set_xticks(range(5),["≤35","(35,75]","(75,115]","(115,150]",">150"])
        ax.set_xlabel("观测浓度区间/("+UNIT+")",labelpad=3);ax.set_ylabel(("RMSE" if i==0 else "平均偏差")+"/("+UNIT+")",labelpad=3)
        ax.text(.025,.975,chr(97+i)+".",transform=ax.transAxes,va="top");drawing.open_axes(ax)
        if i==0:
            ax.set_ylim(0,np.ceil(max(bounds)/25)*25+10)
            for x,n in enumerate(parts[0].n):ax.text(x,.94,f"$n$={n}",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=6.5)
            ax.legend(handles=[Line2D([],[],color="black",marker=m,linestyle=l,markerfacecolor="white",markersize=3.,
                markeredgewidth=.5,lw=.65,label=c[2]) for c,m,l in zip(cases,markers,lines)],loc="upper left",bbox_to_anchor=(.025,.80),borderpad=0,handlelength=2.4,labelspacing=.45)
        else:
            ax.set_ylim(np.floor(min(bounds)/25)*25-5,max(15,np.ceil(max(bounds)/10)*10+5));ax.axhline(0,color="black",lw=.5,ls=(0,(4,3)))
    return fig


def figure_scatter(predictions, metrics, frozen):
    frames=[predictions[("main",42,"parent_epoch100",o)] for o in OBJECTIVES[:2]]
    maximum=max(max(f.observed_pm25.max(),f.predicted_pm25.max()) for f in frames)
    minimum=min(0,min(f.predicted_pm25.min() for f in frames));lim=(np.floor(minimum/25)*25,np.ceil(maximum/25)*25)
    fig,axes=plt.subplots(2,2,figsize=(160*MM,140*MM))
    fig.subplots_adjust(left=.115,right=.97,bottom=.10,top=.975,wspace=.38,hspace=.34)
    adopted=frozen["decisions"]["main"]["selected_objective"]=="quantile_0p75"
    for i,(ax,frame,objective) in enumerate(zip(axes[0],frames,OBJECTIVES[:2])):
        high=frame.observed_pm25.gt(75)
        ax.scatter(frame.loc[~high,"observed_pm25"],frame.loc[~high,"predicted_pm25"],s=4.,c=".65",linewidths=0,alpha=.6)
        ax.scatter(frame.loc[high,"observed_pm25"],frame.loc[high,"predicted_pm25"],s=9.,facecolors="none",edgecolors="black",linewidths=.5)
        ax.plot(lim,lim,"--",color="black",lw=.65);ax.set_xlim(lim);ax.set_ylim(lim);ax.set_aspect("equal",adjustable="box")
        ax.set_xlabel("观测PM₂.₅/("+UNIT+")",labelpad=3);ax.set_ylabel("估计PM₂.₅/("+UNIT+")",labelpad=3)
        row=metrics.loc[metrics.fold.eq("main")&metrics.seed.eq(42)&metrics.arm.eq("parent_epoch100")&metrics.objective.eq(objective)].iloc[0]
        ax.text(.035,.96,chr(97+i)+".",transform=ax.transAxes,va="top")
        ax.text(.035,.86,f"R²={row.r2:.3f}\nRMSE={row.rmse_all:.2f}",transform=ax.transAxes,va="top",linespacing=1.35)
        ax.text(.96,.04,"平方损失" if i==0 else "q75（内层采用）" if adopted else "q75（固定消融）",transform=ax.transAxes,ha="right",va="bottom")
        drawing.open_axes(ax)
    ax=axes[1,0]
    for frame,line,label in zip(frames,("-","--"),("平方损失","固定q75")):
        error=frame.loc[frame.observed_pm25.gt(75),"predicted_pm25"]-frame.loc[frame.observed_pm25.gt(75),"observed_pm25"]
        values=np.sort(error.to_numpy());ax.step(values,np.arange(1,len(values)+1)/len(values),where="post",color="black",ls=line,lw=.65,label=label)
    ax.axvline(0,color="black",lw=.5,ls=(0,(4,3)));ax.set_ylim(0,1.03);ax.set_xlabel("PM₂.₅>75估计误差/("+UNIT+")",labelpad=3);ax.set_ylabel("累积比例",labelpad=3)
    ax.text(.035,.96,"c.",transform=ax.transAxes,va="top");drawing.open_axes(ax)
    axes[1,1].set_axis_off()
    axes[1,1].legend(handles=[Line2D([],[],color=".65",marker="o",linestyle="none",markersize=2.,label="观测≤75"),
        Line2D([],[],color="black",marker="o",markerfacecolor="white",linestyle="none",markersize=3.,label="观测>75"),
        Line2D([],[],color="black",lw=.65,ls="--",label="固定q75（c）"),
        Line2D([],[],color="black",lw=.65,label="平方损失（c）"),
        Line2D([],[],color="black",lw=.65,ls="--",label="1:1（a、b）")],loc="center",labelspacing=.6)
    save("figure3_fixed_seed42_predictions.csv",pd.concat([f.assign(objective=o) for f,o in zip(frames,OBJECTIVES[:2])],ignore_index=True))
    return fig


def write_report(summary, changes, frozen, inner, guards, done, peak):
    primary=changes.loc[changes.contrast.eq("quantile_0p75_vs_fixed_MSE")&changes.arm.eq("parent_epoch100")]
    columns=["fold","rmse_all_change_pct_mean","rmse_pollution_change_pct_mean","rmse_gt115_change_pct_mean","rmse_gt150_change_pct_mean",
        "rmse_clean_change_pct_mean","bias_pollution_difference_mean","below_fraction_pollution_difference_mean"]
    save("primary_parent100_q75_vs_MSE.csv",primary)
    display=primary[columns].rename(columns={"fold":"验证期","rmse_all_change_pct_mean":"整体变化/%","rmse_pollution_change_pct_mean":">75变化/%",
        "rmse_gt115_change_pct_mean":">115变化/%","rmse_gt150_change_pct_mean":">150变化/%","rmse_clean_change_pct_mean":"≤75变化/%",
        "bias_pollution_difference_mean":">75偏差变化","below_fraction_pollution_difference_mean":"低估比例变化/百分点"})
    display["验证期"]=display["验证期"].map(drawing.FOLD_LABELS);display["低估比例变化/百分点"]*=100
    decisions=pd.DataFrame([dict(fold=f,**r) for f,r in frozen["decisions"].items()]);save("frozen_inner_decisions.csv",decisions)
    selected_text="；".join(f"{drawing.FOLD_LABELS[f]}："+("采用q75" if r["selected_objective"]=="quantile_0p75" else "保留平方损失，q75仅固定消融") for f,r in frozen["decisions"].items())
    peak_primary=peak.loc[peak.arm.eq("parent_epoch100")&peak.objective.isin(OBJECTIVES[:2])]
    short=[f"本轮只把高风险回归分支从平方损失改为固定q=.75，基础分支、门控、原history26特征、路由spec、数据及合成权重.25保持。新增内层回归{done['new_inner_regressor_fits']}次、真实前缀门控{done['new_inner_real_only_gate_fits']}次；外层q75分支{done['new_outer_quantile_regressor_fits']}次、0新门控，0新GAN，复用18套GAN。", "",
        selected_text+"。主对照固定原第100轮GAN的q75对MSE；原尺度时序GAN作为预指定次要对照，不按外层选臂。", "",display.round(2).to_markdown(index=False),"",
        "2023-01-10观测231.2，原第100轮GAN三个固定种子的结果：","",peak_primary[["seed","objective","predicted_pm25","error","tail_prediction","mixing_fraction"]].round(2).to_markdown(index=False),"",
        "低估比例指估计低于真实观测的日期比例，不是门控概率或污染漏报率；偏差为估计减观测。q75改变估计目标，不能保证均值无偏，必须连同普通日误差及过估判断。","",
        "未增强三个seed槽实际共享同一seed42模型和q75拟合，每折每目标仅1个独立模型，不算3次重复证据；其他臂均保存三个固定seed，SD不是置信区间。>150仍仅3/2/7天。前日及更早实测历史滚动更新属于当日估计；旧验证继续探索，未新增测试评价或替换旧主方案。"]
    (REPORT/"简短汇报.md").write_text("\n".join(short),encoding="utf-8")
    long=short+["","真实内层逐年度guard：","",guards.round(3).to_markdown(index=False),"","全部36组结果：","",
        summary[["fold","arm","objective","saved_seed_slots","independent_tail_models","rmse_all_mean","rmse_pollution_mean","bias_pollution_mean","below_fraction_pollution_mean","rmse_gt115_mean","rmse_gt150_mean","rmse_clean_mean","bias_clean_mean","pollution_precision_mean","pollution_recall_mean"]].round(3).to_markdown(index=False),"",
        "控制和q75同X/y/weights，只有tail.loss与tail.quantile两参数变化；基础模型、门控、混合比例和源对象hash保留。内层门控只拟合各年度之前的真实数据，没有复用含未来年份的外层门控。两个年度guard同时通过才采用q75，任何拒绝不阻止展示预先声明的固定消融。原生成物化资格保持，回归目标的变化不代表新的化学机理验证。"]
    (REPORT/"完整结果.md").write_text("\n".join(long),encoding="utf-8")
    (REPORT/"图注.md").write_text("\n\n".join([
        "图1 原第100轮GAN、history26固定路由、合成权重.25的q75与平方损失对照：>75日期RMSE（a）、平均偏差（b）及估计低于观测的日期比例（c）。3种子均值±样本SD，偏差为估计减观测；固定q75即使被真实内层拒绝也作为消融展示，不等同采用。普通日成本另见图2及CSV。",
        "图2 主验证期观测浓度区间RMSE（a）与偏差（b）。原GAN为主对照，原尺度时序GAN为预指定次要；仅tail损失目标变化，其他输入、权重及路由保持。误差棒为3固定seed样本SD，n为日期数量，>150仅3天。",
        "图3 主验证期原第100轮GAN固定seed42：MSE（a）与q75（b）观测-估计散点，共同轴限且等比例，虚线1:1；观测>75为空心黑点，其余浅灰实心。c为>75日期预测误差经验累积分布，竖线0表示零误差。q75标签明确内层采用或固定消融；不按外层选择较好seed，完整三seed峰日结果另列。",
        "未增强的3个seed槽共享同一seed42拟合，每折每目标只有1个独立模型；不能把SD=0视作3次独立稳定性证据。q75是预先固定的上分位目标，非条件均值无偏保证。真实内层选择独立于旧外层，旧验证仍为探索性，没有新盲测或新增GAN训练。"]),encoding="utf-8")


def main():
    loaded=load_complete()
    if loaded is None:print(json.dumps({"status":"awaiting_complete","partial_results_published":False}));return
    metrics,bins,frozen,inner,guards,done,pairings=loaded
    FIGURES.mkdir(parents=True,exist_ok=True)
    summary=aggregate(metrics,pairings);changes=contrasts(metrics)
    predictions,peak,obs_hashes=prediction_audit(metrics,frozen)
    write_report(summary,changes,frozen,inner,guards,done,peak)
    drawing.style()
    figures=[("Fig01_高值误差偏差及低估比例",figure_comparison(summary)),("Fig02_主验证期浓度段误差",figure_bins(bins)),
        ("Fig03_固定种子真实散点及误差分布",figure_scatter(predictions,metrics,frozen))]
    dimensions=[]
    for name,fig in figures:
        fig.savefig(FIGURES/(name+".png"),dpi=600);fig.savefig(FIGURES/(name+".svg"));dimensions.append(dict(name=name,width_mm=fig.get_figwidth()/MM,height_mm=fig.get_figheight()/MM));plt.close(fig)
    HASHES[str(Path(__file__).resolve())]=sha(__file__)
    assert all(sha(p)==h for p,h in HASHES.items())
    audit=dict(status="passed",sources_sha256=HASHES,sources_unchanged=True,validation_rows=108,bin_rows=540,groups=36,
        primary_contrast="parent_epoch100 fixed_q75 vs identical MSE tail",secondary_arm="raw_transition prespecified",
        only_loss_and_quantile_changed=True,base_gate_and_mixing_exactly_unchanged_in_predictions=True,
        training_selected_predictions_equal_inner_frozen_source=True,all_saved_predictions_recomputed=True,
        real_only_independent_tail_models_per_fold_objective=1,real_only_seed_slots_not_independent=True,
        paired_percentages_computed_per_seed=True,no_outer_reselection=True,no_seed_selection=True,
        q75_rejected_inner_still_labelled_fixed_ablation=True,observation_hashes=obs_hashes,
        new_GAN_fits=0,old_GAN_models_reused=18,new_inner_regressor_fits=done["new_inner_regressor_fits"],
        new_inner_real_only_gates=done["new_inner_real_only_gate_fits"],new_outer_quantile_fits=done["new_outer_quantile_regressor_fits"],
        new_outer_gate_fits=0,no_report_fitting=True,no_model_loading=True,no_old_test_scoring=True,old_incumbents_replaced=False,
        figures=dimensions,raster_dpi=600,font_size_pt=7,pdf_written=False)
    (REPORT/"report_integrity_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"status":"complete","report":str(REPORT),"figures":3,"new_outer_q75_fits":done["new_outer_quantile_regressor_fits"]},ensure_ascii=False))


if __name__=="__main__":main()
