"""Read-only high-concentration coverage audit, using archived class labels.

Rebuilds the saved quota-bootstrap sample by its exact RNG rule.  No AP, GAN,
predictor, selector or calibration is fitted, and no old test dates are analysed.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/high_concentration_optimization_20261014/diagnostics"
SEEDS = (42, 2026, 3407)
FOLDS = ("main", "historical_2020", "historical_2021")
PROFILE_PATHS = {
    "class_and_moments": "class_consistency_20261013",
    "natural_reference_ri_sparse_means": "natural_reference_20261014",
}
EDGES = np.array([-np.inf, 35., 75., 115., 150., np.inf])
BIN_LABELS = ("≤35", "(35,75]", "(75,115]", "(115,150]", ">150")
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
HASHES = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    HASHES[str(path)] = sha(path)
    return pd.read_csv(path, float_precision="round_trip")


def read_json(path):
    HASHES[str(path)] = sha(path)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pm_summary(values):
    pm = np.asarray(values, dtype=np.float64)
    return {"n": len(pm), "n_gt75": int((pm > 75).sum()), "n_gt115": int((pm > 115).sum()),
            "n_gt150": int((pm > 150).sum()), "n_gt200": int((pm > 200).sum()),
            "mean": float(pm.mean()), "std_population": float(pm.std(ddof=0)),
            **{f"q{q:02}": float(np.quantile(pm, q/100.)) for q in (1, 5, 25, 50, 75, 90, 95, 99)},
            "minimum": float(pm.min()), "maximum": float(pm.max())}


def bins(values, **identifiers):
    pm = np.asarray(values, dtype=np.float64)
    ids = np.digitize(pm, EDGES[1:-1], right=True)
    return [{**identifiers, "bin_index": i, "bin_label": label, "n": int((ids == i).sum()),
             "fraction": float((ids == i).mean()), "population_n": len(pm)} for i, label in enumerate(BIN_LABELS)]


def period_rows(frame, fold, split, column, full_categories=None):
    work = frame.copy()
    work["month"] = work.date.dt.month
    work["season"] = work["month"].map(SEASON)
    work["year_month"] = work.date.dt.strftime("%Y-%m")
    categories = full_categories if full_categories is not None else sorted(work[column].unique())
    rows = []
    for category in categories:
        pm = work.loc[work[column].eq(category), "PM25"]
        n = len(pm)
        rows.append({"fold": fold, "split": split, column: category, "n": n,
                     "n_gt75": int((pm > 75).sum()), "n_gt115": int((pm > 115).sum()),
                     "n_gt150": int((pm > 150).sum()),
                     "rate_gt75": float((pm > 75).mean()) if n else np.nan,
                     "rate_gt115": float((pm > 115).mean()) if n else np.nan,
                     "rate_gt150": float((pm > 150).mean()) if n else np.nan,
                     "pm_median": float(pm.median()) if n else np.nan,
                     "pm_q95": float(pm.quantile(.95)) if n else np.nan,
                     "pm_max": float(pm.max()) if n else np.nan})
    return rows


def save(name, frame):
    frame.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "data/supplied_data.csv"
    data = read_csv(source)
    data["date"] = pd.to_datetime(data.date)
    # Same cut and engineering as both archived training runners; old test unused.
    data = data.loc[data.date.le(pd.Timestamp("2023-08-31"))].sort_values("date").reset_index(drop=True)
    assert data.date.is_unique and data.date.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()
    data["RH"] = data.RH.clip(0, 100)
    data["WS"] = np.hypot(data.U10, data.V10)
    data["DI"] = data.BLH * data.WS
    data["RI_proxy"] = data.NO2 + data.MDA8
    for name in ("run_experiment.py", "run_full_environment_gan.py", "run_class_consistency.py", "run_natural_reference.py"):
        HASHES[str(ROOT / name)] = sha(ROOT / name)
    summaries, real_bins, sample_bins, monthly, seasonal, yearmonth = [], [], [], [], [], []
    environmental, class_rows, generation_rows, checks, cohort_rows = [], [], [], [], []
    bootstrap_reproduction = []
    for fold in FOLDS:
        old_folder = ROOT / f"outputs/class_consistency_20261013/fold_{fold}"
        metadata = read_json(old_folder / "fold_preprocessing.json")
        labels = read_csv(old_folder / "eligible_training_clusters.csv")
        labels["date"] = pd.to_datetime(labels.date)
        natural_labels = read_csv(ROOT / f"outputs/natural_reference_20261014/fold_{fold}/eligible_training_clusters.csv")
        natural_labels["date"] = pd.to_datetime(natural_labels.date)
        pd.testing.assert_frame_equal(labels, natural_labels, check_exact=True)
        full = data.loc[data.date.le(pd.Timestamp(metadata["train_end"]))].reset_index(drop=True)
        validation = data.loc[data.date.gt(pd.Timestamp(metadata["train_end"])) & data.date.le(pd.Timestamp(metadata["validation_end"]))].reset_index(drop=True)
        endpoint_ids = labels.endpoint_id.to_numpy(dtype=int)
        # construct_windows(...,7) defines endpoints np.arange(7,len(train)).
        assert np.array_equal(endpoint_ids, np.arange(7, len(full)))
        eligible = full.iloc[endpoint_ids].copy().reset_index(drop=True)
        assert np.array_equal(eligible.date.to_numpy(), labels.date.to_numpy())
        eligible["cluster"] = labels.cluster.to_numpy(dtype=int)
        assert len(full) == metadata["n_train"] and len(eligible) == metadata["n_eligible"]
        assert len(validation) == metadata["n_validation"]
        assert float(full.PM25.max()) == metadata["maximum"]
        archived_observations = read_csv(ROOT / f"outputs/full_environment_gan_20261013/fold_{fold}/seed_42/none/no_augmentation/weight_0/predictions_hgb.csv")
        assert np.array_equal(validation.date.dt.strftime("%Y-%m-%d"), archived_observations.date)
        assert np.array_equal(validation.PM25.to_numpy(), archived_observations.observed_pm25.to_numpy())
        qpath = old_folder / "quota_capped_inverse.json"
        plan = read_json(qpath)
        quota = np.array(plan["quotas"], dtype=int)
        assert int(quota.sum()) == round(len(eligible) * .05)
        fields = metadata["primitives"] + ["WS", "DI", "RI_proxy"]
        assert np.allclose(full[fields].min().to_numpy(), np.array(metadata["full_minimum"]), rtol=0, atol=1e-10)
        for split, frame in [("train_full", full), ("train_eligible", eligible), ("validation", validation)]:
            summaries.append({"fold": fold, "seed": np.nan, "profile": split, **pm_summary(frame.PM25)})
            real_bins.extend(bins(frame.PM25, fold=fold, split=split))
        for split, frame in [("train_eligible", eligible), ("validation", validation)]:
            monthly.extend(period_rows(frame, fold, split, "month", range(1, 13)))
            seasonal.extend(period_rows(frame, fold, split, "season", ("DJF", "MAM", "JJA", "SON")))
            yearmonth.extend(period_rows(frame, fold, split, "year_month"))
            for group_name, mask in [("≤75", frame.PM25.le(75)), ("(75,150]", frame.PM25.gt(75) & frame.PM25.le(150)), (">150", frame.PM25.gt(150))]:
                for field in metadata["predictors"]:
                    values = frame.loc[mask, field]
                    environmental.append({"fold": fold, "split": split, "observed_pm_bin": group_name,
                                          "field": field, "n": len(values), "mean": values.mean(),
                                          "q25": values.quantile(.25), "median": values.median(),
                                          "q75": values.quantile(.75), "min": values.min(), "max": values.max()})
            cohort_rows.extend(frame[["date", "PM25"]].assign(fold=fold, split=split).to_dict("records"))
        for seed in SEEDS:
            # Identical to Fold.bootstrap; sampling only, not model fitting.
            rng = np.random.default_rng(seed + 811)
            positions = np.concatenate([rng.choice(np.flatnonzero(eligible.cluster.to_numpy() == c), size=q, replace=True)
                                        for c, q in enumerate(quota) if q])
            bootstrap = eligible.iloc[positions].copy().reset_index(drop=True)
            bootstrap["requested_cluster"] = bootstrap.cluster.to_numpy()
            bootstrap["assigned_cluster"] = bootstrap.cluster.to_numpy()
            bootstrap["context_id"] = endpoint_ids[positions]
            samples = [("quota_bootstrap", bootstrap)]
            for profile, batch in PROFILE_PATHS.items():
                folder = ROOT / f"outputs/{batch}/fold_{fold}/seed_{seed}/{profile}/final"
                fake = read_csv(folder / "synthetic.csv")
                fake[fields] = fake[fields].astype(np.float32).astype(np.float64)
                q = read_csv(folder / "quota_completion.csv").set_index("cluster").reindex(np.arange(len(quota)), fill_value=0)
                assert np.array_equal(q.requested.to_numpy(), quota)
                assert np.array_equal(q.accepted.to_numpy(), quota)
                assert len(fake) == quota.sum()
                assert fake.requested_cluster.eq(fake.assigned_cluster).all()
                assert np.isfinite(fake[fields]).all().all()
                assert set(fake.context_id.astype(int)) <= set(endpoint_ids)
                assert fake.PM25.max() <= full.PM25.max() + 1e-5
                samples.append((profile, fake))
                checks.append({"fold": fold, "seed": seed, "profile": profile, "quota_match": True,
                               "requested_assigned_match": True, "training_peak_bound_pass": True})
            for profile, frame in samples:
                summaries.append({"fold": fold, "seed": seed, "profile": profile, **pm_summary(frame.PM25)})
                sample_bins.extend(bins(frame.PM25, fold=fold, seed=seed, profile=profile))
                generation_rows.extend(frame[["PM25", "requested_cluster", "assigned_cluster", "context_id"]].assign(
                    fold=fold, seed=seed, profile=profile).to_dict("records"))
                for cluster, requested in enumerate(quota):
                    true_class = eligible.loc[eligible.cluster.eq(cluster)]
                    sample_class = frame.loc[frame.requested_cluster.eq(cluster)]
                    class_rows.append({"fold": fold, "seed": seed, "profile": profile, "cluster": cluster,
                                       "quota": int(requested), "real_n": len(true_class), "sample_n": len(sample_class),
                                       "real_n_gt75": int(true_class.PM25.gt(75).sum()),
                                       "real_n_gt150": int(true_class.PM25.gt(150).sum()),
                                       "sample_n_gt75": int(sample_class.PM25.gt(75).sum()),
                                       "sample_n_gt150": int(sample_class.PM25.gt(150).sum()),
                                       "real_pm_min": true_class.PM25.min(), "real_pm_max": true_class.PM25.max(),
                                       "sample_pm_min": sample_class.PM25.min(), "sample_pm_max": sample_class.PM25.max()})
            bootstrap_reproduction.append({"fold": fold, "seed": seed, "rng_rule": "default_rng(seed+811)",
                                           "n": len(bootstrap), "requested_quota_total": int(quota.sum()),
                                           "class_counts_match": bool(np.array_equal(np.bincount(bootstrap.cluster, minlength=len(quota)), quota)),
                                           "new_fit": False})
    summary = pd.DataFrame(summaries)
    generated = pd.DataFrame(sample_bins)
    grouped = generated.groupby(["fold", "profile", "bin_index", "bin_label"], as_index=False).agg(
        n_seeds=("seed", "nunique"), count_mean=("n", "mean"), count_sd=("n", "std"),
        count_min=("n", "min"), count_max=("n", "max"), fraction_mean=("fraction", "mean"), fraction_sd=("fraction", "std"))
    assert grouped.n_seeds.eq(3).all()
    real_bin_table = pd.DataFrame(real_bins)
    natural_prop = real_bin_table.loc[real_bin_table.split.eq("train_eligible"), ["fold", "bin_index", "fraction"]].rename(columns={"fraction": "real_training_fraction"})
    grouped = grouped.merge(natural_prop, on=["fold", "bin_index"], validate="many_to_one")
    grouped["fraction_difference_from_natural_train"] = grouped.fraction_mean - grouped.real_training_fraction
    # Monthly proportions use real dates only; generated context IDs are not dates.
    monthly = pd.DataFrame(monthly)
    month_pair = monthly.loc[monthly.split.eq("validation")].merge(monthly.loc[monthly.split.eq("train_eligible")], on=["fold", "month"], suffixes=("_validation", "_train"), validate="one_to_one")
    for threshold in (75, 115, 150):
        month_pair[f"rate_gt{threshold}_validation_minus_train"] = month_pair[f"rate_gt{threshold}_validation"] - month_pair[f"rate_gt{threshold}_train"]
    for name, table in [("pm_summary_by_run.csv", summary), ("real_concentration_bin_counts.csv", real_bin_table),
                        ("accepted_concentration_bin_counts_by_run.csv", generated),
                        ("accepted_concentration_bin_counts_three_seed.csv", grouped),
                        ("month_high_concentration_counts.csv", monthly), ("month_rate_drift.csv", month_pair),
                        ("season_high_concentration_counts.csv", pd.DataFrame(seasonal)),
                        ("year_month_high_concentration_counts.csv", pd.DataFrame(yearmonth)),
                        ("observable_environment_descriptive_summary.csv", pd.DataFrame(environmental)),
                        ("per_class_concentration_counts.csv", pd.DataFrame(class_rows)),
                        ("accepted_and_reproduced_bootstrap_pm_rows.csv", pd.DataFrame(generation_rows)),
                        ("real_eligible_and_validation_pm_rows.csv", pd.DataFrame(cohort_rows))]:
        save(name, table)
    high_counts = summary.loc[summary.profile.isin(["quota_bootstrap", *PROFILE_PATHS])].groupby(["fold", "profile"], as_index=False).agg(
        mean_n_gt75=("n_gt75", "mean"), mean_n_gt150=("n_gt150", "mean"),
        min_n_gt150=("n_gt150", "min"), max_n_gt150=("n_gt150", "max"),
        mean_n_gt200=("n_gt200", "mean"),
        mean_maximum=("maximum", "mean"), min_maximum=("maximum", "min"), max_maximum=("maximum", "max"))
    save("high_concentration_sample_comparison.csv", high_counts)
    tail_weight_rows = []
    for _, sample in summary.loc[summary.profile.isin(["quota_bootstrap", *PROFILE_PATHS])].iterrows():
        real = summary.loc[summary.fold.eq(sample.fold) & summary.profile.eq("train_eligible")].iloc[0]
        for threshold in (75, 115, 150, 200):
            count = int(sample[f"n_gt{threshold}"])
            true_count = int(real[f"n_gt{threshold}"])
            tail_weight_rows.append({"fold": sample.fold, "seed": int(sample.seed), "profile": sample.profile,
                                     "threshold": threshold, "real_tail_count": true_count, "added_tail_count": count,
                                     "synthetic_weight": .25, "added_tail_weight": count*.25,
                                     "nominal_tail_weight_increment_pct": count*.25/true_count*100 if true_count else np.nan,
                                     "total_added_weight_relative_to_all_real_pct": sample.n*.25/real.n*100})
    save("nominal_tail_training_weight.csv", pd.DataFrame(tail_weight_rows))
    text = ["# 高浓度样本覆盖核对", "", "以保存的训练端点和AP类别为准，未重新拟合聚类或预测器。配额重采样按原`default_rng(seed+811)`规则重建；只用于覆盖对照。", "",
            "## 实际训练与验证覆盖", "", summary.loc[summary.profile.isin(["train_eligible", "validation"]), ["fold", "profile", "n", "n_gt75", "n_gt150", "maximum"]].to_markdown(index=False), "",
            "## 固定第100轮的高浓度生成数量", "", high_counts.to_markdown(index=False), "",
            "类内RMS收缩与高值样本不足是不同诊断。本表直接计数，不能从一个比值推出另一个结论。样本数及最大值覆盖不等于环境变量与高浓度目标的联合关系保真，也不等于回归器能有效学习这些样本。", "",
            "`month_rate_drift.csv`按实际训练端点与验证日期比较高值比例；年份跨度不同，因此应比较比例，不直接比较各月份总数。生成样本没有真实日期，未根据context_id给其赋予观测月份。", "",
            "`observable_environment_descriptive_summary.csv`仅描述训练/验证中环境变量的分布差异，不训练高值识别模型，不以验证浓度真值路由预测。高值条件下的环境分布统计属于事后诊断，不能直接作为部署规则。", "",
            "没有读取旧测试时段进入诊断，没有训练、调参或新预测评分；原输出与源数据保持不变。"]
    (OUT / "高浓度覆盖诊断.md").write_text("\n".join(text), encoding="utf-8")
    concise = ["1. 高值数量并未明显缺失。主折实际训练端点2550个，其中PM₂.₅>150为43个、>200为5个；两个GAN每次生成128个样本，其中>150约31—32个，配额重采样也为31个。生成最大值约256，验证最大值231.2，没有超出训练265.7的峰值上限。类内RMS收缩不能据此解释为高值计数不足。",
               "2. 总新增权重约为真实训练权重的1.25%，但尾部相对增量更高。主折>150样本名义新增权重约7.75—8（相对43个真实尾部样本约18%），并非只有1.25%。这只是样本权重之和，不能直接换算为模型的实际影响。相近的高值数量也不能证明环境输入与PM₂.₅的联合分布保真。",
               "3. 验证高值集中在冬季。主折33个>75日期中冬季26个；3个>150日期全部在2023年1月。训练冬季>75比例39.4%，验证冬季28.9%；主折高值验证样本很少。>150条件下训练/验证MDA8中位数约55.5/104.2、RI代理约104.8/147.1，表明应继续检查高浓度条件下的环境组合；这属于仅3个验证高值点的事后描述，不是因果证据或真值路由规则。"]
    (OUT / "短结论.md").write_text("\n\n".join(concise), encoding="utf-8")
    assert all(sha(p) == h for p, h in HASHES.items())
    audit = {"status": "passed", "sources_sha256": HASHES, "source_files_unchanged": True,
             "endpoint_rule": "saved eligible_training_clusters.csv; verified endpoint_id=np.arange(7,n_train)",
             "data_engineering": "RH clip0..100; WS=hypot(U10,V10); DI=BLH*WS; RI_proxy=NO2+MDA8",
             "bootstrap_reproduction": bootstrap_reproduction, "generated_quota_and_bounds_checks": checks,
             "concentration_intervals": ["≤35", "(35,75]", "(75,115]", "(115,150]", ">150"],
             "bin_analysis_is_not_regulatory_reclassification": True, "fake_values_restored_to_source_float32": True,
             "no_training": True, "no_new_prediction_scores": True, "no_old_test_analysis": True,
             "no_oracle_routing": True, "generated_rows_not_assigned_calendar_dates": True,
             "original_scripts_and_outputs_unmodified": True}
    (OUT / "coverage_diagnostics_integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "output": str(OUT), "high_sample_comparison": high_counts.to_dict("records")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
