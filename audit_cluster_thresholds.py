"""Read-only training-data audit of AP balance and correlation thresholds.

No clustering, GAN fitting, predictor fitting, validation scoring or test scoring.
Uses stored AP assignments and prescribed capped quotas from the completed run.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "outputs/class_consistency_20261013"
OUT = ROOT / "outputs/cluster_threshold_audit_20261014"


def balance(counts):
    counts = np.asarray(counts, dtype=float)
    return float(1 - counts.var() / counts.mean() ** 2)


def weighted_corr(x, y, weights):
    w = weights / weights.sum()
    x = x - w @ x
    y = y - w @ y
    return float((w @ (x * y)) / np.sqrt((w @ (x * x)) * (w @ (y * y))))


def main():
    data = pd.read_csv(ROOT / "data/supplied_data.csv", float_precision="round_trip")
    data["date"] = pd.to_datetime(data.date)
    data["WS"] = np.hypot(data.U10, data.V10)
    data["DI"] = data.BLH * data.WS
    data["RI_proxy"] = data.NO2 + data.MDA8
    rows, classes = [], []
    for fold in ["main", "historical_2020", "historical_2021"]:
        folder = SOURCE / f"fold_{fold}"
        prep = json.loads((folder / "fold_preprocessing.json").read_text(encoding="utf-8"))
        quota = json.loads((folder / "quota_capped_inverse.json").read_text(encoding="utf-8"))
        labels = pd.read_csv(folder / "eligible_training_clusters.csv")
        train = data[data.date <= pd.Timestamp(prep["train_end"])].reset_index(drop=True)
        real = train.iloc[labels.endpoint_id.to_numpy()].reset_index(drop=True)
        c = labels.cluster.to_numpy()
        n = np.asarray(quota["eligible_counts"])
        q = np.asarray(quota["quotas"])
        w = q[c] / n[c]
        row = dict(fold=fold, n_clusters=len(n), B_original_ap=prep["clustering"]["B"],
                   B_eligible=balance(n), B_eligible_plus_synthetic=balance(n+q),
                   B_all_ap_plus_synthetic=balance(np.asarray(quota["ap_counts"])+q),
                   original_threshold=0.6, original_trigger=prep["clustering"]["expansion_triggered"],
                   n_real=len(real), n_synthetic=int(q.sum()))
        for feature in ["DI", "RI_proxy", "NO2", "SLP", "U500"]:
            row[f"r_full_train_{feature}"] = float(train.PM25.corr(train[feature]))
            row[f"r_eligible_natural_{feature}"] = float(real.PM25.corr(real[feature]))
            row[f"r_quota_weighted_{feature}"] = weighted_corr(real.PM25.to_numpy(), real[feature].to_numpy(), w)
        for k in range(len(n)):
            subset = real[c == k]
            for feature in ["DI", "RI_proxy", "NO2", "SLP", "U500"]:
                classes.append(dict(fold=fold, cluster=k, feature=feature,
                                    n_real=len(subset), quota=int(q[k]),
                                    r=float(subset.PM25.corr(subset[feature]))))
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "training_balance_and_correlation.csv", index=False)
    by_class = pd.DataFrame(classes)
    by_class.to_csv(OUT / "training_within_class_correlations.csv", index=False)
    quality = pd.read_csv(SOURCE / "accepted_quality.csv")
    generated = quality[quality.checkpoint_strategy == "final"].groupby(["fold", "profile"])[["corr_pm_di", "corr_pm_ri_proxy"]].agg(["mean", "min", "max", "count"])
    generated.to_csv(OUT / "accepted_final_correlations.csv")
    print(summary.round(6).to_string(index=False))
    print("\nFinal generated-set correlations (three-seed descriptive summaries):")
    print(generated.round(6).to_string())
    for feature in ["DI", "RI_proxy", "NO2", "SLP", "U500"]:
        # Report sufficiently populated clusters separately; no significance claim.
        s = by_class[(by_class.feature == feature) & (by_class.n_real >= 10)].copy()
        s["absolute_r"] = s.r.abs()
        print(f"\nNi>=10 within-class median |r| for {feature}:")
        print(s.groupby("fold").absolute_r.agg(["median", "count"]).round(6).to_string())
    (OUT / "audit_scope.json").write_text(json.dumps(dict(
        source=str(SOURCE), training_data_only=True,
        no_reclustering=True, no_model_fitting=True, no_validation_or_test_scoring=True,
        balance_after_merge_uses_fixed_original_ap_labels=True,
        correlation_threshold_applied_before_clustering=True,
        note="Original AP counts and seven-day eligible endpoint counts are distinct."
    ), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
