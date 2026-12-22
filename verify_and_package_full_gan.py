"""Recalculate saved results and preserve a validation-selected diagnostic arm."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib

import full_environment_gan as joint
import run_experiment as ex
import optimize_experiment as opt
import numpy as np
import pandas as pd
import joblib

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"full_environment_gan_20261013")
    args=parser.parse_args();out=args.output.resolve()
    if not (out/"full_environment_report_complete.json").exists():
        raise RuntimeError("Complete the experiment and report before packaging.")
    protocol=opt.read_json(out/"protocol_before_training.json")["protocol"]
    source_path=ROOT/"data"/"supplied_data.csv"
    if hashlib.sha256(source_path.read_bytes()).hexdigest()!=protocol["source_csv_sha256"]:
        raise AssertionError("The frozen source table changed.")
    data=pd.read_csv(source_path,float_precision="round_trip")
    data["date"]=pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    data=ex.engineer(data.sort_values("date").reset_index(drop=True))
    metrics=pd.read_csv(out/"validation_metrics.csv",float_precision="round_trip")
    quality=pd.read_csv(out/"accepted_quality.csv",float_precision="round_trip")
    maximum_metric_error=0.
    for row in metrics.to_dict("records"):
        fold=out/f"fold_{row['fold']}"
        prep=opt.read_json(fold/"fold_preprocessing.json")
        path=fold/f"seed_{int(row['seed'])}"/row["policy"]/row["role"]/f"weight_{row['synthetic_weight']:g}"/f"predictions_{row['kind']}.csv"
        prediction=pd.read_csv(path,parse_dates=["date"],float_precision="round_trip")
        if not (prediction.date.min()>pd.Timestamp(prep["train_end"]) and prediction.date.max()<=pd.Timestamp(prep["validation_end"])):
            raise AssertionError("Prediction dates cross the frozen boundaries.")
        truth=data.set_index("date").loc[prediction.date,"PM25"].to_numpy()
        np.testing.assert_allclose(prediction.observed_pm25.to_numpy(),truth,rtol=0,atol=1e-10)
        actual=ex.metrics(truth,prediction.predicted_pm25.to_numpy())
        error=max(abs(actual[k]-row[k]) for k in ["rmse_all","rmse_pollution","mae"] if actual[k] is not None)
        maximum_metric_error=max(maximum_metric_error,error)
    if maximum_metric_error>1e-10:
        raise AssertionError(f"Saved metric error {maximum_metric_error}")
    generation_checks=[]
    for row in quality.to_dict("records"):
        fold=out/f"fold_{row['fold']}"
        prep=opt.read_json(fold/"fold_preprocessing.json")
        train=data[data.date<=pd.Timestamp(prep["train_end"])].reset_index(drop=True)
        eligible=pd.read_csv(fold/"eligible_training_clusters.csv")
        centers=pd.read_csv(fold/"cluster_centers.csv",float_precision="round_trip")
        quotas=np.array(opt.read_json(fold/f"quota_{row['policy']}.json")["quotas"])
        folder=fold/f"seed_{int(row['seed'])}"/row["policy"]/row["role"]
        frame=pd.read_csv(folder/"synthetic.csv",float_precision="round_trip")
        # Restore the originally generated float32 quantities from CSV text.
        frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
        completion=pd.read_csv(folder/"quota_completion.csv")
        counts=frame.requested_cluster.value_counts().reindex(np.arange(len(quotas)),fill_value=0).to_numpy()
        logged=np.zeros(len(quotas),dtype=int)
        logged[completion.cluster.to_numpy(int)]=completion.accepted.to_numpy(int)
        np.testing.assert_array_equal(counts,logged)
        assert np.all(counts<=quotas)
        ids=frame.context_id.to_numpy(int)
        known=eligible.set_index("endpoint_id").cluster.loc[ids].to_numpy()
        np.testing.assert_array_equal(known,frame.requested_cluster.to_numpy())
        assigned=ex.classify_generated(frame,prep["selection"]["selected"],centers,prep["clustering"])
        np.testing.assert_array_equal(assigned,frame.assigned_cluster.to_numpy())
        assert train.date.iloc[ids].max()<=pd.Timestamp(prep["train_end"])
        check=joint.accepted_physics(frame,train,int(quotas.sum()))
        assert check["peak_exceedance_rate"]==0
        assert check["quota_complete"]==bool(row["quota_complete"])
        assert check["passed"]==bool(row["passed"])
        generation_checks.append(dict(fold=row["fold"],seed=int(row["seed"]),policy=row["policy"],role=row["role"],
            counts_match_saved_quota_log=True,training_context_ids_match_classes=True,physics_match=check["passed"]))
    loss_rows=[]
    for folder in out.glob("fold_*/seed_*/*/*"):
        path=folder/"training_losses.csv"
        if not path.exists():
            continue
        loss=pd.read_csv(path,float_precision="round_trip")
        adversarial=loss[loss.phase=="adversarial"]
        role=folder.name
        assert len(loss)==protocol["generator_base_config"]["pretrain_epochs"]+protocol["generator_base_config"]["epochs"]
        loss_rows.append(dict(path=str(path),role=role,peak_max=float(loss.peak.max()),
            adversarial_diffusion_violation_mean=float(adversarial.diffusion.mean()),
            adversarial_chemistry_violation_mean=float(adversarial.chemistry.mean()),
            diffusion_penalty_applied_fraction=float((adversarial.diffusion>1e-12).mean()) if role=="covariance" else 0.,
            chemistry_penalty_applied_fraction=float((adversarial.chemistry>1e-12).mean()) if role=="covariance" else 0.))
    assert len(loss_rows)==24 and max(r["peak_max"] for r in loss_rows)==0
    pd.DataFrame(loss_rows).to_csv(out/"loss_activation_audit.csv",index=False)
    source_audit=opt.read_json(ROOT/"data"/"source_audit.json")
    workbook_hash=hashlib.sha256(Path(source_audit["source"]).read_bytes()).hexdigest()
    assert workbook_hash==source_audit["source_sha256"]
    audit=dict(completed=True,metrics_recomputed=len(metrics),maximum_metric_difference=maximum_metric_error,
        generated_sets_rechecked=len(generation_checks),training_logs_rechecked=len(loss_rows),
        all_generated_peak_checks_pass=True,all_context_and_class_inventory_checks_pass=True,
        full_predictor_columns=joint.PREDICTORS,source_workbook_unchanged=True,
        source_workbook_sha256=workbook_hash,no_test_evaluation=True)
    ex.dump_json(out/"full_integrity_audit.json",audit)
    # This fixed arm has both all-day and pollution improvement in main validation.
    # Preserve all seeds rather than picking the most favorable one.
    assessment=pd.read_csv(out/"controlled_candidate_assessment.csv")
    target=assessment[(assessment.policy=="patent_inverse")&np.isclose(assessment.synthetic_weight,.25)&(assessment.kind=="svr")]
    candidate=out/"diagnostic_svr_candidate"
    candidate.mkdir(exist_ok=True)
    if len(target)!=1 or not bool(target.iloc[0].eligible_controlled_candidate):
        ex.dump_json(candidate/"not_packaged.json",dict(reason="The fixed SVR arm did not pass all frozen candidate conditions."))
    else:
        prep=opt.read_json(out/"fold_main"/"fold_preprocessing.json")
        train=data[data.date<=pd.Timestamp(prep["train_end"])].reset_index(drop=True)
        ids=pd.read_csv(out/"fold_main"/"eligible_training_clusters.csv").endpoint_id.to_numpy(int)
        validation=data[(data.date>pd.Timestamp(prep["train_end"]))&(data.date<=pd.Timestamp(prep["validation_end"]))]
        reproduction=[]
        for seed in protocol["seeds"]:
            folder=out/"fold_main"/f"seed_{seed}"/"patent_inverse"/"covariance"
            frame=pd.read_csv(folder/"synthetic.csv",float_precision="round_trip")
            frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
            x=np.concatenate([train.iloc[ids][joint.PREDICTORS].to_numpy(float),frame[joint.PREDICTORS].to_numpy(float)])
            y=np.concatenate([train.PM25.to_numpy()[ids],frame.PM25.to_numpy(float)])
            weights=np.concatenate([np.ones(len(ids)),np.full(len(frame),.25)])
            spec=opt.model_grid("svr","same_day")[0]
            model=opt.fit_weighted(opt.make_model(spec,seed),spec,x,y,weights)
            prediction=model.predict(validation[joint.PREDICTORS].to_numpy(float))
            previous=pd.read_csv(folder/"weight_0.25"/"predictions_svr.csv",float_precision="round_trip")
            difference=float(np.max(np.abs(prediction-previous.predicted_pm25.to_numpy())))
            assert difference<1e-10,difference
            joblib.dump(dict(model=model,predictors=joint.PREDICTORS,task="same_day",
                training_end=prep["train_end"],synthetic_weight=.25,policy="patent_inverse",seed=seed),candidate/f"predictor_seed_{seed}.joblib")
            reproduction.append(dict(seed=seed,maximum_prediction_difference=difference,**ex.metrics(validation.PM25.to_numpy(),prediction)))
        pd.DataFrame(reproduction).to_csv(candidate/"reproduction.csv",index=False)
        ex.dump_json(candidate/"candidate_frozen.json",dict(status="Diagnostic candidate; no independent blind-test confirmation",
            seeds=protocol["seeds"],policy="patent_inverse",synthetic_weight=.25,role="covariance",kind="svr",
            chosen_without_test_period=True,selected_on_reused_main_validation=True,
            main_assessment=target.iloc[0].to_dict(),
            historical_folds_used_other_prefixed_policy="capped_inverse",additional_reproduction_fits=3))
    print(f"Integrity checks passed: {len(metrics)} metric rows and {len(generation_checks)} generated sets",flush=True)


if __name__=="__main__":
    main()
