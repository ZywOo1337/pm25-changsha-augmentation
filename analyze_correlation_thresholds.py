"""Pre-fixed training-only correlation/AP threshold sensitivity audit.

Only the correlation filter changes (.20/.25/.30). No GAN, predictor or
validation/test labels are loaded. The .30 AP states are reused, not refit.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil
import time

import run_experiment as ex  # sklearn initializes before torch on this host.
from optimization_utils import allocate_with_caps, POLICIES
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "outputs" / "class_consistency_20261013"
FOLDS = {"main": "2022-02-28", "historical_2020": "2020-02-29", "historical_2021": "2021-02-28"}
THRESHOLDS = [.20, .25, .30]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def weighted_statistics(y, ri, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    cy, cr = y - weights @ y, ri - weights @ ri
    covariance = float(weights @ (cy * cr))
    denominator = float(np.sqrt((weights @ cy**2) * (weights @ cr**2)))
    return dict(covariance=covariance, correlation=None if denominator <= 0 else covariance / denominator,
                effective_sample_size=float(1 / (weights**2).sum()))


def moment_bound(class_frame, probabilities):
    p = np.asarray(probabilities, dtype=float)
    p = p / p.sum()
    mu_y, mu_ri = class_frame.pm_mean.to_numpy(), class_frame.ri_mean.to_numpy()
    between = float(p @ ((mu_y - p @ mu_y) * (mu_ri - p @ mu_ri)))
    within_max = float(p @ (class_frame.pm_std.to_numpy() * class_frame.ri_std.to_numpy()))
    actual_within = float(p @ class_frame.pm_ri_covariance.to_numpy())
    return dict(between_covariance=between, maximum_within_covariance=within_max,
                upper_bound=between + within_max, actual_covariance=between + actual_within,
                nonnegative_direction_not_excluded=bool(between + within_max >= 0))


def load_training_prefix(source, train_end):
    # Reading all Date cells identifies the prefix; pollutant/environment cells
    # beyond this fold's training end are never loaded into a DataFrame.
    dates = pd.read_csv(source, usecols=["Date"])
    all_dates = pd.to_datetime(dates.Date.astype(str), format="%Y%m%d")
    if not all_dates.is_monotonic_increasing or all_dates.duplicated().any():
        raise RuntimeError("Training-prefix loader requires the supplied chronological unique dates.")
    n_rows = int((all_dates <= pd.Timestamp(train_end)).sum())
    raw = pd.read_csv(source, nrows=n_rows, float_precision="round_trip")
    raw["date"] = pd.to_datetime(raw.Date.astype(str), format="%Y%m%d")
    assert len(raw) == n_rows and raw.date.max() <= pd.Timestamp(train_end)
    return ex.engineer(raw.reset_index(drop=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "correlation_threshold_sensitivity_20261014")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    frozen = out / "protocol_before_analysis.json"
    if frozen.exists():
        raise FileExistsError("This fixed audit has already been started; select a new output directory.")
    source = ROOT / "data" / "supplied_data.csv"
    old_protocol = read_json(OLD / "protocol_before_training.json")["protocol"]
    old_cfg = old_protocol["generator_base_config"]
    keys = ["window", "vif_threshold", "imbalance_threshold", "ap_damping", "ap_preference_quantile",
            "ap_max_iter", "ap_convergence_iter"]
    base_cfg = {key: old_cfg[key] for key in keys}
    source_hash = sha(source)
    assert source_hash == old_protocol["source_csv_sha256"]
    protocol = dict(correlation_thresholds=THRESHOLDS, folds=FOLDS, other_parameters=base_cfg,
        quota_policy="capped_inverse", cap_multiplier=3., quota_ratio=.05,
        n_expected_new_ap_fits=6, n_expected_reused_ap_states=3, n_gan_fits=0, n_predictor_fits=0,
        reference=str(OLD), reference_protocol_sha256=sha(OLD / "protocol_before_training.json"),
        source_csv_sha256=source_hash, source_label_loader="read Date only, then per-fold pd.read_csv(nrows=train-prefix-length)",
        no_validation_or_test_labels_loaded=True, no_hyperparameter_or_threshold_selection=True,
        moment_targets="all eligible real endpoint class empirical population means/std, raw PM25 and RI_proxy",
        bound="U=between_class_covariance+sum(p_c*std_PM,c*std_RI,c); U<0 disproves exact all-class moments with RI>=0",
        nonnegative_bound_does_not_prove_full_joint_feasibility=True, imbalance_trigger_kept_at=.6)
    ex.dump_json(frozen, dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(), protocol=protocol))
    snapshot = out / "code_snapshot"
    snapshot.mkdir()
    for filename in [Path(__file__).name, "run_experiment.py", "physics.py", "optimization_utils.py"]:
        shutil.copyfile(ROOT / filename, snapshot / filename)
    ex.dump_json(out / "code_sha256.json", {p.name: sha(p) for p in snapshot.iterdir()})
    summary, classes, reference_checks, fit_events = [], [], [], []
    started = time.time()
    with threadpool_limits(limits=4):
        for fold, train_end in FOLDS.items():
            train = load_training_prefix(source, train_end)
            ids = np.arange(int(base_cfg["window"]), len(train))
            real = train.iloc[ids].reset_index(drop=True)
            for threshold in THRESHOLDS:
                print(f"AP sensitivity started fold={fold} threshold={threshold:.2f}", flush=True)
                cfg = dict(base_cfg, correlation_threshold=threshold)
                folder = out / f"fold_{fold}" / f"threshold_{threshold:.2f}"
                folder.mkdir(parents=True, exist_ok=True)
                selected, selection = ex.fit_feature_selection(train, cfg)
                if threshold == .30:
                    old_folder = OLD / f"fold_{fold}"
                    prep = read_json(old_folder / "fold_preprocessing.json")
                    cluster = prep["clustering"]
                    centers = pd.read_csv(old_folder / "cluster_centers.csv", float_precision="round_trip")
                    inventory = pd.read_csv(old_folder / "eligible_training_clusters.csv", float_precision="round_trip")
                    labels = inventory.cluster.to_numpy(dtype=int)
                    counts = np.asarray(cluster["counts"], dtype=int)
                    np.testing.assert_array_equal(inventory.endpoint_id.to_numpy(dtype=int), ids)
                    np.testing.assert_array_equal(pd.to_datetime(inventory.date).to_numpy(), real.date.to_numpy())
                    assert selected == prep["selection"]["selected"] and prep["n_train"] == len(train)
                    np.testing.assert_array_equal(centers[selected + ["PM25"]].to_numpy(float),
                        train.iloc[np.asarray(cluster["center_indices"], dtype=int)][selected + ["PM25"]].to_numpy(float))
                    old_quota = read_json(old_folder / "quota_capped_inverse.json")
                    np.testing.assert_array_equal(np.bincount(labels, minlength=len(counts)), old_quota["eligible_counts"])
                    fit_event = dict(fold=fold, threshold=threshold, ap_fitted=False, reused_ap=True,
                        reused_files_sha256={n: sha(old_folder / n) for n in ["fold_preprocessing.json", "cluster_centers.csv", "eligible_training_clusters.csv", "quota_capped_inverse.json"]})
                    reference_checks.append(dict(fold=fold, threshold=threshold, selected_exact=True,
                        centers_exact=True, endpoint_inventory_exact=True, eligible_counts_exact=True,
                        reused_ap=True, ap_fit_count=0))
                else:
                    all_labels, counts, centers, cluster = ex.cluster_training(train, selected, cfg)
                    labels = all_labels[ids]
                    fit_event = dict(fold=fold, threshold=threshold, ap_fitted=True, reused_ap=False,
                                     n_iter=int(cluster["n_iter"]))
                fit_events.append(fit_event)
                n_classes = len(counts)
                eligible_counts = np.bincount(labels, minlength=n_classes)
                total = round(len(real) * .05)
                quotas = allocate_with_caps(counts, total, **POLICIES["capped_inverse"])
                if threshold == .30:
                    np.testing.assert_array_equal(quotas, old_quota["quotas"])
                supported = bool((eligible_counts[quotas > 0] > 0).all())
                full_support = bool((eligible_counts > 0).all())
                assigned = ex.classify_generated(real, selected, centers, cluster)
                class_records = []
                for c in range(n_classes):
                    row = dict(fold=fold, threshold=threshold, cluster=c, ap_count=int(counts[c]),
                               eligible_count=int(eligible_counts[c]), quota=int(quotas[c]))
                    values = real.iloc[np.flatnonzero(labels == c)]
                    if len(values):
                        cy = values.PM25.to_numpy(float)
                        cr = values.RI_proxy.to_numpy(float)
                        row.update(pm_mean=float(cy.mean()), pm_std=float(cy.std(ddof=0)),
                                   ri_mean=float(cr.mean()), ri_std=float(cr.std(ddof=0)),
                                   pm_ri_covariance=float(np.mean((cy-cy.mean())*(cr-cr.mean()))))
                    else:
                        row.update({key: None for key in ["pm_mean", "pm_std", "ri_mean", "ri_std", "pm_ri_covariance"]})
                    class_records.append(row)
                class_frame = pd.DataFrame(class_records)
                classes.extend(class_records)
                natural = weighted_statistics(real.PM25.to_numpy(float), real.RI_proxy.to_numpy(float), np.ones(len(real)))
                quota_stats = weighted_statistics(real.PM25.to_numpy(float), real.RI_proxy.to_numpy(float),
                    quotas[labels]/eligible_counts[labels]) if supported else None
                natural_bound = moment_bound(class_frame, eligible_counts) if full_support else None
                quota_bound = moment_bound(class_frame, quotas) if full_support else None
                if full_support:
                    np.testing.assert_allclose(natural_bound["actual_covariance"], natural["covariance"], rtol=1e-12, atol=1e-10)
                    np.testing.assert_allclose(quota_bound["actual_covariance"], quota_stats["covariance"], rtol=1e-12, atol=1e-10)
                rare = (eligible_counts > 0) & (eligible_counts < 10)
                row = dict(fold=fold, train_end=train_end, correlation_threshold=threshold,
                    ap_fitted=fit_event["ap_fitted"], selected_features="|".join(selected), n_features=len(selected),
                    n_train=len(train), n_eligible=len(real), n_clusters=n_classes, B=float(cluster["B"]),
                    original_B_lt_0_6_trigger=bool(cluster["expansion_triggered"]),
                    minimum_eligible_class_count=int(eligible_counts.min()), n_rare_classes=int(rare.sum()),
                    rare_class_fraction=float(rare.mean()), rare_endpoint_fraction=float(eligible_counts[rare].sum()/len(real)),
                    rare_quota_fraction=float(quotas[rare].sum()/total), quota_total=total,
                    maximum_quota=int(quotas.max()), all_quota_classes_have_history=supported,
                    all_ap_classes_have_history=full_support, zero_quota_classes=int((quotas==0).sum()),
                    real_endpoint_classifier_match_fraction=float((assigned==labels).mean()),
                    natural_RI_r=natural["correlation"], natural_RI_covariance=natural["covariance"],
                    quota_RI_r=None if quota_stats is None else quota_stats["correlation"],
                    quota_RI_covariance=None if quota_stats is None else quota_stats["covariance"],
                    natural_exact_class_moments_U=None if natural_bound is None else natural_bound["upper_bound"],
                    quota_exact_class_moments_U=None if quota_bound is None else quota_bound["upper_bound"],
                    quota_upper_bound_negative=None if quota_bound is None else bool(quota_bound["upper_bound"]<0),
                    natural_upper_bound_negative=None if natural_bound is None else bool(natural_bound["upper_bound"]<0))
                summary.append(row)
                centers.to_csv(folder / "cluster_centers.csv", index=False)
                pd.DataFrame(dict(endpoint_id=ids, date=real.date.to_numpy(), cluster=labels)).to_csv(folder / "eligible_training_clusters.csv", index=False)
                ex.dump_json(folder / "analysis.json", dict(summary=row, selection=selection, clustering=cluster,
                    quotas=quotas.tolist(), eligible_counts=eligible_counts.tolist(), natural_covariance_bound=natural_bound,
                    quota_covariance_bound=quota_bound, fit_event=fit_event,
                    maximum_loaded_label_date=str(train.date.max().date()), n_validation_labels_loaded=0, n_test_labels_loaded=0))
                print(f"AP sensitivity complete fold={fold} threshold={threshold:.2f} clusters={n_classes} "
                      f"B={cluster['B']:.6f} quota_RI={row['quota_RI_r']} U={row['quota_exact_class_moments_U']}", flush=True)
    pd.DataFrame(summary).to_csv(out / "threshold_sensitivity_summary.csv", index=False)
    pd.DataFrame(classes).to_csv(out / "class_moment_and_quota_statistics.csv", index=False)
    ex.dump_json(out / "ap_fit_inventory.json", dict(events=fit_events,
        new_ap_fits=sum(x["ap_fitted"] for x in fit_events), reused_ap_states=sum(x["reused_ap"] for x in fit_events)))
    ex.dump_json(out / "reference_reuse_checks.json", reference_checks)
    assert len(summary) == 9 and sum(x["ap_fitted"] for x in fit_events) == 6
    assert sha(source) == source_hash
    lines = ["# 相关筛选阈值的训练集敏感性审计", "",
        "预先固定 |r| 筛选阈值0.20、0.25、0.30；VIF、DI/RI强制保留、原AP参数、B<0.6触发和5%限额逆频配额均保持不变。",
        "本审计实际拟合6个AP，复用已核对一致的3个0.30 AP；没有训练GAN或预测器，没有加载验证/测试标签，也没有依据结果选择阈值。", "",
        "|训练折|阈值|特征数|AP类别数|B|最小端点类N|N<10类数|稀疏配额比例|quota真实RI r|quota U|自然U|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"|{r['fold']}|{r['correlation_threshold']:.2f}|{r['n_features']}|{r['n_clusters']}|{r['B']:.3f}|"
            f"{r['minimum_eligible_class_count']}|{r['n_rare_classes']}|{100*r['rare_quota_fraction']:.2f}%|"
            f"{r['quota_RI_r']:.3f}|{r['quota_exact_class_moments_U']:.3f}|{r['natural_exact_class_moments_U']:.3f}|")
    lines += ["", "U<0足以说明在该类别配额下，保持全部真实类均值/标准差与全局RI协方差非负不能同时成立；U≥0只表示此二阶界没有排除可行性，不证明联合物理化学保真。", ""]
    for fold in FOLDS:
        rows = [r for r in summary if r["fold"] == fold]
        neg = [f"{r['correlation_threshold']:.2f}" for r in rows if r["quota_upper_bound_negative"]]
        selections = "; ".join(f"{r['correlation_threshold']:.2f}: {r['selected_features'].replace('|', ', ')}" for r in rows)
        lines.append(f"- {fold}：quota U为负的预设阈值为{', '.join(neg) if neg else '无'}。筛选结果：{selections}。")
    lines += ["", "每折自然真实RI r不受聚类标签影响，三个筛选阈值下应完全一致；配额r与U可变，是聚类划分和逆频重加权共同造成的变化。",
        "不能凭这一训练集统计替换0.30或0.60，更不能以训练统计变化宣称预测性能改善。所有9组分布与数值留档，供解释结构问题。"]
    (out / "相关阈值敏感性训练审计.md").write_text("\n".join(lines), encoding="utf-8")
    ex.dump_json(out / "analysis_complete.json", dict(completed=True, combinations=9, new_ap_fits=6,
        reused_ap_states=3, generator_fits=0, predictor_fits=0, validation_labels_loaded=0, test_labels_loaded=0,
        maximum_loaded_label_date=max(FOLDS.values()), source_unchanged=True, source_csv_sha256=source_hash,
        elapsed_seconds=time.time()-started, original_trigger_unchanged=True))


if __name__ == "__main__":
    main()
