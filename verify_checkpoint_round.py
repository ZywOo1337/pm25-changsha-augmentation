"""Recompute saved study predictions and package an exploratory main candidate.

No model fitting or test-period evaluation. Verify primary and dense follow-up
separately; preserve all original failures.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import shutil

import run_experiment as ex
import full_environment_gan as joint
import optimize_experiment as opt
import numpy as np
import pandas as pd
import joblib

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch",type=Path,default=ROOT/"outputs"/"gan_checkpoint_reconstruction_20261013")
    parser.add_argument("--dense",type=Path,default=ROOT/"outputs"/"dense_early_checkpoint_20261013")
    parser.add_argument("--scaling",type=Path,default=ROOT/"outputs"/"svr_scaling_control_20261013")
    args=parser.parse_args();out=args.batch.resolve();dense=args.dense.resolve();scaling=args.scaling.resolve()
    for folder,marker in [(out,"checkpoint_reconstruction_report_complete.json"),(dense,"dense_checkpoint_complete.json"),(scaling,"svr_scaling_complete.json")]:
        if not (folder/marker).exists():
            raise RuntimeError(f"Incomplete results: {folder}")
    protocol=opt.read_json(out/"protocol_before_training.json")["protocol"]
    source=ROOT/"data"/"supplied_data.csv"
    assert hashlib.sha256(source.read_bytes()).hexdigest()==protocol["source_sha256"]
    data=pd.read_csv(source,float_precision="round_trip")
    data["date"]=pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    data=ex.engineer(data.sort_values("date").reset_index(drop=True))
    metrics=pd.read_csv(out/"validation_metrics.csv",float_precision="round_trip")
    quality=pd.read_csv(out/"accepted_quality.csv",float_precision="round_trip")
    errors=[]
    for r in metrics.to_dict("records"):
        fold=out/f"fold_{r['fold']}";prep=opt.read_json(fold/"fold_preprocessing.json")
        middle="baseline" if r["role"]!="covariance_gan" else f"recon_{r['reconstruction_weight']:g}"
        path=fold/f"seed_{int(r['seed'])}"/r["policy"]/middle/r["checkpoint_strategy"]/f"predictions_{r['role']}_{r['kind']}.csv"
        prediction=pd.read_csv(path,parse_dates=["date"],float_precision="round_trip")
        assert prediction.date.min()>pd.Timestamp(prep["train_end"])
        assert prediction.date.max()<=pd.Timestamp(prep["validation_end"])
        truth=data.set_index("date").loc[prediction.date,"PM25"].to_numpy()
        np.testing.assert_array_equal(truth,prediction.observed_pm25.to_numpy())
        actual=ex.metrics(truth,prediction.predicted_pm25.to_numpy())
        errors.extend(abs(actual[k]-r[k]) for k in ["rmse_all","rmse_pollution","mae"] if actual[k] is not None)
    for r in quality.to_dict("records"):
        fold=out/f"fold_{r['fold']}";prep=opt.read_json(fold/"fold_preprocessing.json")
        folder=fold/f"seed_{int(r['seed'])}"/r["policy"]/f"recon_{r['reconstruction_weight']:g}"/r["checkpoint_strategy"]
        if not r["selected_checkpoint_available"]:
            assert r["n_generated"]==0 and (folder/"selection_failure.json").exists()
            continue
        frame=pd.read_csv(folder/"synthetic.csv",float_precision="round_trip")
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        train=data[data.date<=pd.Timestamp(prep["train_end"])].reset_index(drop=True)
        quotas=np.array(opt.read_json(fold/f"quota_{r['policy']}.json")["quotas"])
        completion=pd.read_csv(folder/"quota_completion.csv")
        got=frame.requested_cluster.value_counts().reindex(range(len(quotas)),fill_value=0).to_numpy()
        logged=np.zeros(len(quotas),dtype=int);logged[completion.cluster.to_numpy(int)]=completion.accepted.to_numpy(int)
        np.testing.assert_array_equal(got,logged);assert np.all(got<=quotas)
        inventory=pd.read_csv(fold/"eligible_training_clusters.csv").set_index("endpoint_id")
        np.testing.assert_array_equal(inventory.cluster.loc[frame.context_id.to_numpy(int)].to_numpy(),frame.requested_cluster.to_numpy())
        centers=pd.read_csv(fold/"cluster_centers.csv",float_precision="round_trip")
        assigned=ex.classify_generated(frame,prep["selection"]["selected"],centers,prep["clustering"])
        np.testing.assert_array_equal(assigned,frame.assigned_cluster.to_numpy())
        actual=joint.accepted_physics(frame,train,int(quotas.sum()))
        assert actual["passed"]==bool(r["passed"])
        assert actual["quota_complete"]==bool(r["quota_complete"])
        assert actual["peak_exceedance_rate"]==0
    dense_metrics=pd.read_csv(dense/"dense_selected_validation.csv",float_precision="round_trip")
    for r in dense_metrics.to_dict("records"):
        prediction=pd.read_csv(dense/f"seed_{int(r['seed'])}"/f"predictions_dense_{r['kind']}.csv",float_precision="round_trip")
        actual=ex.metrics(prediction.observed_pm25.to_numpy(),prediction.predicted_pm25.to_numpy())
        errors.extend(abs(actual[k]-r[k]) for k in ["rmse_all","rmse_pollution","mae"] if actual[k] is not None)
    dense_quality=pd.read_csv(dense/"dense_selected_quality.csv")
    train=data[data.date<=pd.Timestamp("2022-02-28")].reset_index(drop=True)
    quota=np.array(opt.read_json(dense/"quota_capped_inverse.json")["quotas"])
    for r in dense_quality.to_dict("records"):
        frame=pd.read_csv(dense/f"seed_{int(r['seed'])}"/"synthetic_dense_selected.csv",float_precision="round_trip")
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        actual=joint.accepted_physics(frame,train,int(quota.sum()))
        assert actual["passed"]==bool(r["passed"])
        counts=frame.requested_cluster.value_counts().reindex(range(len(quota)),fill_value=0).to_numpy()
        np.testing.assert_array_equal(counts,quota)
    assert max(errors)<1e-10
    legacy=pd.read_csv(out/"legacy_training_trajectory_comparison.csv")
    dense_trajectory=pd.read_csv(dense/"dense_training_trajectory_comparison.csv")
    assert legacy.max_final_generator_difference.max()==0
    assert dense_trajectory.maximum_last_epoch_parameter_difference.max()==0
    book=opt.read_json(ROOT/"data"/"source_audit.json")
    workbook_hash=hashlib.sha256(Path(book["source"]).read_bytes()).hexdigest()
    assert workbook_hash==book["source_sha256"]
    # Keep both the legacy mode used by the 2x2 trial and the frozen-real mode
    # showing that the small gain survives a fixed real-data normalization.
    candidate=out/"exploratory_recon2_svr_candidate";candidate.mkdir(exist_ok=True)
    validation=data[(data.date>pd.Timestamp("2022-02-28"))&(data.date<=pd.Timestamp("2023-08-31"))]
    candidate_checks=[]
    for seed in protocol["seeds"]:
        base=out/"fold_main"/f"seed_{seed}"/"patent_inverse"/"recon_2"/"training_selected"
        payload=joblib.load(base/"predictor_covariance_gan_svr.joblib")
        prediction=payload["model"].predict(validation[joint.PREDICTORS].to_numpy(float))
        expected=pd.read_csv(base/"predictions_covariance_gan_svr.csv",float_precision="round_trip")
        difference=float(np.max(np.abs(prediction-expected.predicted_pm25.to_numpy())))
        assert difference<1e-10
        shutil.copyfile(base/"predictor_covariance_gan_svr.joblib",candidate/f"legacy_predictor_seed_{seed}.joblib")
        frozen=scaling/"fold_main"/f"seed_{seed}"/"covariance_gan"/"recon_2"/"training_selected"/"frozen_real"
        shutil.copyfile(frozen/"predictor_svr.joblib",candidate/f"frozen_real_predictor_seed_{seed}.joblib")
        shutil.copyfile(frozen/"scaler_metadata.json",candidate/f"frozen_real_metadata_seed_{seed}.json")
        choice=opt.read_json(base.parent/"checkpoint_choice.json")
        candidate_checks.append(dict(seed=seed,selected_epoch=choice["selected_epoch"],model_prediction_difference=difference,
            **ex.metrics(validation.PM25.to_numpy(),prediction)))
    pd.DataFrame(candidate_checks).to_csv(candidate/"candidate_reproduction.csv",index=False)
    ex.dump_json(candidate/"candidate_status.json",dict(status="Exploratory validation candidate; not an independent blind-tested final model",
        reconstruction_weight=2.,physics_weight=.2,moment_weight=5.,policy="patent_inverse",ratio=.05,synthetic_weight=.25,
        checkpoint_selection="Training bank A only; bank B audit never reselects",seeds=protocol["seeds"],
        main_candidate_chosen_after_reused_validation_comparison=True,
        historical_2020_all_day_error_still_worse_than_no_augmentation=True,
        saved_modes=["legacy_augmented","frozen_real"],no_test_evaluation=True,no_new_fit_in_packaging=True))
    ex.dump_json(out/"checkpoint_round_integrity_audit.json",dict(completed=True,primary_metric_rows=len(metrics),
        dense_metric_rows=len(dense_metrics),primary_generation_sets=len(quality),dense_generation_sets=len(dense_quality),
        maximum_metric_recalculation_difference=max(errors),last_epoch_trajectory_difference=0.,
        source_workbook_unchanged=True,source_sha256=workbook_hash,
        candidate_models_saved=6,candidate_prediction_reproduction_max=max(r["model_prediction_difference"] for r in candidate_checks),
        no_model_fitting=True,no_test_evaluation=True))
    print(f"Verified {len(metrics)} primary + {len(dense_metrics)} dense metrics, candidate copies saved.",flush=True)


if __name__=="__main__":
    main()
