"""Decompose saved guarded predictions; no fitting or prediction rule changes."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT / "outputs/high_concentration_optimization_20261014"
OUT = ROOT / "outputs/peak_followup_20261014/diagnostics"
OLD = ROOT / "outputs/class_consistency_20261013"
FOLDS = ("main", "historical_2020", "historical_2021")
SEEDS = (42, 2026, 3407)
ENV_CHANGE_FIELDS = ("NO2", "MDA8", "DI", "RI_proxy", "BLH", "RH", "T2m", "WS")
INPUT_FIELDS = ("PM25_lag1", "PM25_lag2", "PM25_lag3", "PM25_recent_change", "PM25_recent_acceleration",
                "NO2", "NO2_change", "DI", "DI_change", "RI_proxy", "RI_proxy_change", "BLH", "BLH_change", "RH", "RH_change")
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")


def read_json(path):
    HASHES[str(path)] = sha(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(name, table):
    table.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = read_csv(ROOT / "data/supplied_data.csv")
    co_present = "CO" in data.columns
    assert not co_present
    data["date"] = pd.to_datetime(data.Date.astype(str), format="%Y%m%d")
    data = data.loc[data.date.le("2023-08-31")].sort_values("date").reset_index(drop=True)
    data["RH"] = data.RH.clip(0, 100)
    data["WS"] = np.hypot(data.U10, data.V10)
    data["DI"] = data.BLH * data.WS
    data["RI_proxy"] = data.NO2 + data.MDA8
    for lag in (1, 2, 3):
        data[f"PM25_lag{lag}"] = data.PM25.shift(lag)
    data["PM25_recent_change"] = data.PM25_lag1 - data.PM25_lag2
    data["PM25_recent_acceleration"] = data.PM25_lag1 - 2*data.PM25_lag2 + data.PM25_lag3
    # This field is for retrospective diagnosis only; its t target is not an input.
    data["observed_current_change_DIAGNOSTIC_ONLY"] = data.PM25 - data.PM25_lag1
    for field in ENV_CHANGE_FIELDS:
        data[field+"_lag1"] = data[field].shift(1)
        data[field+"_change"] = data[field] - data[field+"_lag1"]
    frozen = read_json(PREVIOUS / "inner_selection_frozen.json")
    complete = read_json(PREVIOUS / "experiment_complete.json")
    assert complete["completed"] and complete["no_test_evaluation"]
    daily, thresholds, train_inputs = [], [], []
    max_reconstruction_difference = 0.
    for fold in FOLDS:
        meta = read_json(OLD / f"fold_{fold}/fold_preprocessing.json")
        labels = read_csv(OLD / f"fold_{fold}/eligible_training_clusters.csv")
        ids = labels.endpoint_id.to_numpy(dtype=int)
        training = data.iloc[ids].copy()
        assert training.date.max() <= pd.Timestamp(meta["train_end"])
        assert np.array_equal(training.date.dt.strftime("%Y-%m-%d"), labels.date)
        validation = data.loc[data.date.gt(meta["train_end"]) & data.date.le(meta["validation_end"])].copy()
        spec = frozen["decisions"][fold]["environment_history_26"]["guarded"]["spec"]
        ramp = training.observed_current_change_DIAGNOSTIC_ONLY
        q10, q90 = float(ramp.quantile(.1)), float(ramp.quantile(.9))
        thresholds.append({"fold": fold, "train_end": meta["train_end"], "n_training_endpoints": len(training),
                           "observed_change_q10_train": q10, "observed_change_q90_train": q90,
                           "observed_change_field_only_retrospective_not_inference_input": True,
                           "guarded_spec": json.dumps(spec, sort_keys=True)})
        for group, mask in [("all_training", np.ones(len(training), dtype=bool)), ("observed_training_gt150", training.PM25.gt(150))]:
            for field in INPUT_FIELDS:
                values = training.loc[mask, field]
                train_inputs.append({"fold": fold, "group": group, "field": field, "n": len(values),
                                     "minimum": values.min(), "q10": values.quantile(.1), "median": values.median(),
                                     "q90": values.quantile(.9), "maximum": values.max()})
        for seed in SEEDS:
            path = PREVIOUS / f"fold_{fold}/seed_{seed}/environment_history_26/original_direction/guarded/predictions.csv"
            pred = read_csv(path)
            pred["date"] = pd.to_datetime(pred.date)
            source = validation[["date", "PM25", *INPUT_FIELDS,
                                 "observed_current_change_DIAGNOSTIC_ONLY", "MDA8", "MDA8_change", "T2m", "T2m_change", "WS", "WS_change"]]
            joined = pred.merge(source, on="date", how="left", validate="one_to_one")
            assert len(joined) == len(validation)
            assert np.array_equal(joined.observed_pm25.to_numpy(), joined.PM25.to_numpy())
            joined = joined.drop(columns="PM25")
            assert joined[list(INPUT_FIELDS)].notna().all().all()
            reconstructed = joined.base_prediction + joined.mixing_fraction * (joined.tail_prediction - joined.base_prediction)
            difference = float(np.max(np.abs(reconstructed - joined.predicted_pm25)))
            max_reconstruction_difference = max(max_reconstruction_difference, difference)
            assert difference < 1e-10
            if spec["mode"] == "gate":
                assert np.allclose(joined.mixing_fraction, joined.gate_probability**spec["power"], rtol=0, atol=1e-12)
                joined["used_gate_probability"] = joined.gate_probability
            else:
                assert spec["mode"] == "blend"
                assert np.allclose(joined.mixing_fraction, spec["alpha"], rtol=0, atol=1e-12)
                # Zero in saved non-gated components is a placeholder, not a probability.
                joined["used_gate_probability"] = np.nan
            joined["fold"] = fold
            joined["seed"] = seed
            joined["mode"] = spec["mode"]
            joined["candidate"] = spec["id"]
            joined["total_underestimate"] = joined.observed_pm25 - joined.predicted_pm25
            joined["tail_underestimate"] = joined.observed_pm25 - joined.tail_prediction
            joined["mixing_shortfall"] = joined.tail_prediction - joined.predicted_pm25
            joined["tail_raise_over_base"] = joined.tail_prediction - joined.base_prediction
            assert np.allclose(joined.total_underestimate, joined.tail_underestimate + joined.mixing_shortfall, atol=1e-10, rtol=0)
            joined["tail_share_of_positive_underestimate"] = np.where(joined.total_underestimate.gt(0),
                                                                       joined.tail_underestimate / joined.total_underestimate, np.nan)
            change = joined.observed_current_change_DIAGNOSTIC_ONLY
            joined["retrospective_ramp_class_NOT_A_ROUTER"] = np.select([change.ge(q90), change.le(q10)],
                                                                       ["rising_above_train_q90", "falling_below_train_q10"], default="middle")
            joined["ramp_lower_train_quantile"] = q10
            joined["ramp_upper_train_quantile"] = q90
            joined["CO_available"] = co_present
            daily.append(joined)
    table = pd.concat(daily, ignore_index=True)
    assert len(table) == 3*(549+365+365)
    save("daily_saved_component_and_input_diagnostics.csv", table)
    save("extreme_days_all_seed.csv", table.loc[table.observed_pm25.gt(150)])
    extreme42 = table.loc[table.seed.eq(42) & table.observed_pm25.gt(150)].sort_values(["fold", "date"])
    save("extreme_days_seed42_context.csv", extreme42)
    save("training_ramp_thresholds.csv", pd.DataFrame(thresholds))
    save("training_observable_input_distribution.csv", pd.DataFrame(train_inputs))
    rows = []
    for fold in FOLDS:
        for seed in SEEDS:
            for group, lo in [("all", -np.inf), ("gt75", 75), ("gt115", 115), ("gt150", 150)]:
                group_data = table.loc[table.fold.eq(fold) & table.seed.eq(seed) & table.observed_pm25.gt(lo)]
                rows.append({"fold": fold, "seed": seed, "group": group, "n": len(group_data),
                             "mode": group_data["mode"].iloc[0], "candidate": group_data.candidate.iloc[0],
                             "mean_total_underestimate": group_data.total_underestimate.mean(),
                             "mean_tail_underestimate": group_data.tail_underestimate.mean(),
                             "mean_mixing_shortfall": group_data.mixing_shortfall.mean(),
                             "mean_used_gate_probability": group_data.used_gate_probability.mean(),
                             "mean_mixing_fraction": group_data.mixing_fraction.mean(),
                             "n_mixing_raises_over_tail": int(group_data.mixing_shortfall.lt(0).sum()),
                             "n_tail_share_at_least80pct_of_positive_underestimate": int((group_data.total_underestimate.gt(0) & group_data.tail_share_of_positive_underestimate.ge(.8)).sum()),
                             "rmse_saved_composite": np.sqrt(np.mean((group_data.predicted_pm25-group_data.observed_pm25)**2)),
                             "rmse_saved_tail_component": np.sqrt(np.mean((group_data.tail_prediction-group_data.observed_pm25)**2))})
    summary = pd.DataFrame(rows)
    save("saved_component_summary_by_seed.csv", summary)
    aggregated = summary.groupby(["fold", "group", "mode", "candidate"], as_index=False).agg(
        n=("n", "first"), seed_count=("seed", "nunique"),
        total_underestimate_mean=("mean_total_underestimate", "mean"),
        tail_underestimate_mean=("mean_tail_underestimate", "mean"),
        mixing_shortfall_mean=("mean_mixing_shortfall", "mean"),
        gate_probability_mean=("mean_used_gate_probability", "mean"),
        mixing_fraction_mean=("mean_mixing_fraction", "mean"),
        composite_rmse_mean=("rmse_saved_composite", "mean"), tail_component_rmse_mean=("rmse_saved_tail_component", "mean"))
    save("saved_component_summary_three_seed.csv", aggregated)
    ramp_rows = []
    for (fold, seed, kind), group_data in table.groupby(["fold", "seed", "retrospective_ramp_class_NOT_A_ROUTER"], sort=False):
        for concentration_group, lower in [("all", -np.inf), ("gt75", 75), ("gt150", 150)]:
            d = group_data.loc[group_data.observed_pm25.gt(lower)]
            ramp_rows.append({"fold": fold, "seed": seed, "retrospective_ramp_class_NOT_A_ROUTER": kind,
                              "observed_pm_group": concentration_group, "n": len(d),
                              "mean_observed_change_DIAGNOSTIC_ONLY": d.observed_current_change_DIAGNOSTIC_ONLY.mean(),
                              "mean_total_underestimate": d.total_underestimate.mean(),
                              "mean_tail_underestimate": d.tail_underestimate.mean(),
                              "mean_mixing_shortfall": d.mixing_shortfall.mean()})
    save("retrospective_ramp_error_groups.csv", pd.DataFrame(ramp_rows))
    peak = extreme42.loc[extreme42.date.eq(pd.Timestamp("2023-01-10"))].iloc[0]
    cols = ["fold", "date", "observed_pm25", "PM25_lag1", "PM25_recent_change", "observed_current_change_DIAGNOSTIC_ONLY",
            "base_prediction", "tail_prediction", "predicted_pm25", "used_gate_probability", "mixing_shortfall", "tail_underestimate", "NO2_change", "DI_change", "RI_proxy_change"]
    report = ["# 最高浓度低估的分解", "",
              f"主峰2023-01-10（seed42）：观测231.2；base={peak.base_prediction:.2f}、tail={peak.tail_prediction:.2f}、合成估计={peak.predicted_pm25:.2f}，门控概率={peak.used_gate_probability:.3f}。总低估{peak.total_underestimate:.2f}中，tail自身缺口{peak.tail_underestimate:.2f}、混合缺口{peak.mixing_shortfall:.2f}。该点的主要缺口在tail回归器，门控已接近1。", "",
              "混合缺口定义为tail−最终估计，正值表示混合压低tail，负值表示混合反而将结果抬高。历史2020使用固定0.5混合，保存的gate_probability=0为占位符，不能当作门控判错；报告将其记为缺失。", "",
              extreme42[cols].round(3).to_markdown(index=False), "",
              "三折>150的三个种子平均分解：", "",
              aggregated.loc[aggregated.group.eq("gt150")].round(3).to_markdown(index=False), "",
              "当日PM₂.₅−前日PM₂.₅只用于事后判断污染上升/回落，不是推理输入或路由条件；上升/回落界限取各折真实训练端点变化的10%/90%分位数。可用于下一轮输入的PM25_recent_change和PM25_recent_acceleration只含t−1及更早观测。环境变化只含当日已观测NO₂、MDA8、DI、RI等与前日之差。数据没有CO，不能构造CO输入。", "",
              "下一轮候选（均须按真实训练内时间验证选定，不按这批高值日挑规则）：", "",
              "1. 前日基准残差回归：训练目标为PM₂.₅(t)−PM₂.₅(t−1)，推理将估计增量加回已知lag1。需要当日环境及前日已测浓度；用于检验绝对浓度学习是否过度平滑，不保证能恢复突增。",
              "2. 过程输入扩展：加入lag1−lag2、历史加速度、NO₂/DI/RI/BLH/RH当日对前日变化。需要现有当日气象、NO₂和MDA8，以及前日记录；不需要CO，不使用当日PM真值决定是否启用某个模型。",
              "3. 尾部回归分辨率对照：在训练内比较更细的叶节点约束及>150分层损失权重，保持输入与门控逻辑一致。需要真实训练浓度仅用于训练加权；推理不需要真实浓度。须同时约束普通日期成本，不能只把门控提高到1。", "",
              "分解是保存组件的代数诊断，不构成原因的统计证明；仅12个>150日期（主3、2020折2、2021折7）不能支持稳定的极端事件规律。未训练、未修改旧预测、未分析旧测试时段。"]
    (OUT / "极端日分解与候选机制.md").write_text("\n".join(report), encoding="utf-8")
    assert all(sha(p) == h for p, h in HASHES.items())
    snapshot = OUT / Path(__file__).name
    shutil.copyfile(Path(__file__), snapshot)
    audit = {"status": "passed", "sources_sha256": HASHES, "source_files_unchanged": True,
             "saved_prediction_rows": len(table), "n_extreme_dates_per_seed": 12,
             "primary_seed_for_case_display": 42, "feature_set": "environment_history_26",
             "augmentation": "original_direction", "policy": "guarded frozen before prior outer evaluation",
             "maximum_composite_reconstruction_abs_error": max_reconstruction_difference,
             "decomposition_identity": "observed-predicted=(observed-tail)+(tail-predicted)",
             "CO_present": False, "observed_current_PM_change_is_diagnostic_only": True,
             "candidate_PM_process_inputs_end_at_t_minus_1": True,
             "no_model_fits": True, "no_new_prediction_rules": True,
             "no_oracle_routing": True, "no_old_test_analysis": True,
             "non_gated_zero_probability_treated_as_inapplicable": True}
    (OUT / "peak_component_diagnostics_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "output": str(OUT), "main_peak_components": {
        "lag1": float(peak.PM25_lag1), "observed_current_change": float(peak.observed_current_change_DIAGNOSTIC_ONLY),
        "probability": float(peak.used_gate_probability), "tail_underestimate": float(peak.tail_underestimate),
        "mixing_shortfall": float(peak.mixing_shortfall)}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
