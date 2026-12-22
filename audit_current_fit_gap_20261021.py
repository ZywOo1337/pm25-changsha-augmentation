"""Read-only checkpoint diagnosis: real training errors and saved time holdouts.

No fitting, label changes, evaluation-based parameter selection, or outer data.
"""
from pathlib import Path
import hashlib
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import sklearn
import aligned_reference_pipeline_20261021 as aligned

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/patent_aligned_reference_20261021"
SCORED = BASE / "allocation_repair"
OUT = ROOT / "diagnostics/method_rationality_20261021/matched_runtime"
CAP = "2021-02-21"
FEATURES = ["MDA8", "NO2", "BLH", "RH", "SLP", "SSR", "T2m", "TCC",
            "U10", "V10", "U100", "V100", "U500", "V500", "U850", "V850",
            "TP", "WS", "DI", "RI_proxy", "XT_same_day_PM", "ZZ_same_day_PM"]
ARMS = ["R22", "G_no_cov_pool", "G_phys_pool", "D_phys_pool"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csv_capped(path, date_column):
    labels = pd.read_csv(path, usecols=[date_column], dtype=str)[date_column]
    if labels.isna().any() or labels.max() > CAP:
        raise ValueError("Date cap failed before loading numeric values")
    return pd.read_csv(path, float_precision="round_trip")


def diag(y, p, baseline):
    r, c = y - baseline, p - baseline
    masks = {"all": np.ones(len(y), bool), "high": y > 75, "ordinary": y <= 75}
    result = {}
    for label, mask in masks.items():
        if not mask.any():
            continue
        result.update({
            f"n_{label}": int(mask.sum()),
            f"rmse_{label}": float(np.sqrt(np.mean((y[mask]-p[mask])**2))),
            f"base_rmse_{label}": float(np.sqrt(np.mean(r[mask]**2))),
            f"correction_alignment_{label}": float(np.mean(r[mask]*c[mask])),
            f"correction_energy_{label}": float(np.mean(c[mask]**2)),
            f"mse_gain_vs_mean_{label}": float(np.mean(r[mask]**2-(r[mask]-c[mask])**2)),
        })
        np.testing.assert_allclose(result[f"mse_gain_vs_mean_{label}"],
            2*result[f"correction_alignment_{label}"]-result[f"correction_energy_{label}"],
            rtol=0, atol=1e-10)
    return result


def main():
    if sklearn.__version__ != "1.7.2":
        raise RuntimeError("Use existing myproject runtime matching checkpoint sklearn1.7.2")
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError("Completed or partial diagnosis must not be overwritten")
    OUT.mkdir(exist_ok=True)
    sources = [SCORED/"fit_ledger.csv", SCORED/"predictions_full_calendar.csv",
               SCORED/"fold_metrics.csv"]
    ledger = pd.read_csv(sources[0])
    predictions = csv_capped(sources[1], "date")
    frozen_metrics = pd.read_csv(sources[2])
    for fold in ["2018", "2019", "2020"]:
        sources.append(BASE/f"fold_{fold}/real_train.csv")
    sources += [ROOT/f"data/archived_day_reference_v1_20261021/{c}.csv"
                for c in ["长沙", "湘潭", "株洲"]]
    sources += [ROOT/"data/multicity_training_prefix_20261018/长沙.csv",
                Path(aligned.__file__)]
    relevant = ledger[ledger.arm.isin(ARMS)]
    sources.extend(Path(p) for p in relevant.path.unique())
    hashes = {str(p): sha(p) for p in sources}
    rows, errors, replays = [], [], []
    replay_frame, _, _ = aligned.load()
    replay_frame = replay_frame.set_index("Date")
    for fold in ["2018", "2019", "2020"]:
        train = csv_capped(BASE/f"fold_{fold}/real_train.csv", "Date")
        dates = pd.to_datetime(train.Date)
        train_y = train.PM25.to_numpy()
        train_b = train[["XT_same_day_PM", "ZZ_same_day_PM"]].mean(axis=1).to_numpy()
        subset = relevant[relevant.fold.astype(str) == fold]
        for row in subset.itertuples():
            if sha(row.path) != row.model_sha256:
                raise AssertionError("Checkpoint differs from frozen ledger")
            val = predictions[(predictions.fold.astype(str)==fold) &
                              (predictions.seed==row.seed) & (predictions.arm==row.arm)]
            valid = val.evaluable.astype(str).str.lower().eq("true")
            val = val.loc[valid].copy()
            assert val.date.min() > train.Date.max()
            # Read the already saved same-cohort zero-fit mean, not raw data.
            mean_file = ROOT/"diagnostics/result_evidence_20261021/零训练邻城均值_完整日历.csv"
            if str(mean_file) not in hashes:
                hashes[str(mean_file)] = sha(mean_file)
            mean = csv_capped(mean_file, "date")
            mean = mean[mean.fold.astype(str)==fold].set_index("date")
            val_b = mean.loc[val.date, "predicted_neighbour_mean"].to_numpy()
            model = joblib.load(row.path)
            with threadpool_limits(limits=2):
                train_p = np.maximum(0, train_b+model.predict(train[FEATURES]))
                replay_val = np.maximum(0, val_b+model.predict(replay_frame.loc[val.date, FEATURES]))
            replay_error = float(np.max(np.abs(replay_val-val.predicted_pm25.to_numpy())))
            if replay_error > 1e-10:
                raise AssertionError(f"Runtime checkpoint replay mismatch: {replay_error}")
            replays.append(replay_error)
            for split, y, p, b in [
                ("real_train", train_y, train_p, train_b),
                ("historical_holdout", val.reference_pm25.to_numpy(),
                 val.predicted_pm25.to_numpy(), val_b),
            ]:
                result = diag(y, p, b)
                rows.append(dict(fold=fold, seed=row.seed, arm=row.arm, split=split, **result))
                if split=="historical_holdout":
                    official = frozen_metrics[(frozen_metrics.fold.astype(str)==fold) &
                        (frozen_metrics.seed==row.seed) & (frozen_metrics.arm==row.arm)].iloc[0]
                    for key in ["all", "high", "ordinary"]:
                        stored_key = "rmse_clean" if key=="ordinary" else "rmse_"+key
                        if stored_key not in official:
                            continue
                        errors.append(abs(result["rmse_"+key]-official[stored_key]))
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/"训练与时间留出误差_全部seed.csv", index=False, encoding="utf-8-sig")
    summary = frame.drop(columns="seed").groupby(["fold", "arm", "split"], as_index=False).mean(numeric_only=True)
    summary.to_csv(OUT/"训练与时间留出误差_三seed均值.csv", index=False, encoding="utf-8-sig")
    assert all(sha(p)==h for p,h in hashes.items())
    verification = dict(new_fits=0, numeric_cap=CAP, no_outer_test=True,
        real_training_rows_only=True, historical_holdouts_previously_reused=True,
        validation_parameter_selection=False, all_frozen_sources_unchanged=True,
        max_saved_metric_difference=max(errors, default=0), source_sha256=hashes,
        max_checkpoint_replay_difference=max(replays, default=0),
        runtime=dict(python=sys.executable, numpy=np.__version__, sklearn=sklearn.__version__),
        checkpoint_sklearn_version="1.7.2",
        caveat="Training error is in-sample, not an independent generalization estimate.")
    (OUT/"verification.json").write_text(json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8")
    chosen = summary[summary.arm.isin(["R22", "G_phys_pool"])][[
        "fold", "arm", "split", "rmse_all", "rmse_high", "rmse_ordinary",
        "mse_gain_vs_mean_all", "mse_gain_vs_mean_high", "mse_gain_vs_mean_ordinary"]]
    sys.stdout.reconfigure(encoding="utf-8")
    print(chosen.round(6).to_string(index=False))
    print(json.dumps({k:v for k,v in verification.items() if k!="source_sha256"}, ensure_ascii=False))


if __name__=="__main__":
    main()
