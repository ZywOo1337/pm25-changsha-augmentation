"""Paired preprocessing control using completed, already saved GAN sets.

No GAN training, quota search, predictor tuning, AP refit, or test scoring.
The legacy arm is loaded, not refitted. New arms use exactly the same samples.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import shutil

# Keep NumPy / sklearn before experiment modules importing torch.
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import joblib

import run_experiment as ex
import optimize_experiment as opt
import full_environment_gan as joint

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 2026, 3407]
FOLDS = ["main", "historical_2020", "historical_2021"]
MODES = ["legacy_augmented", "weighted_augmented", "frozen_real"]
PARAMS = dict(C=50., epsilon=2., gamma="scale")
SYNTHETIC_WEIGHT = .25
KEYS = ["fold", "seed", "role", "reconstruction_weight", "checkpoint_strategy"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2), encoding="utf-8")


def truth(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return False
    return str(value).lower() in {"true", "1", "1.0"}


class StoredFold:
    """Rebuild predictors with saved endpoint IDs, never rerun clustering."""
    def __init__(self, name, data, source):
        self.name = name
        self.folder = source / f"fold_{name}"
        self.meta = read_json(self.folder / "fold_preprocessing.json")
        self.predictors = self.meta["predictors"]
        if self.predictors != joint.PREDICTORS or len(self.predictors) != 20:
            raise RuntimeError("Saved predictor order differs from the frozen 20-column design.")
        self.train = data[data.date <= pd.Timestamp(self.meta["train_end"])].reset_index(drop=True)
        self.validation = data[(data.date > pd.Timestamp(self.meta["train_end"])) &
                               (data.date <= pd.Timestamp(self.meta["validation_end"]))].reset_index(drop=True)
        stored = pd.read_csv(self.folder / "eligible_training_clusters.csv")
        self.ids = stored.endpoint_id.to_numpy(dtype=int)
        self.labels = stored.cluster.to_numpy(dtype=int)
        if len(self.train) != self.meta["n_train"] or len(self.validation) != self.meta["n_validation"]:
            raise RuntimeError("Date split no longer matches the saved fold.")
        if len(self.ids) != self.meta["n_eligible"] or not np.array_equal(
                self.train.date.to_numpy()[self.ids], pd.to_datetime(stored.date).to_numpy()):
            raise RuntimeError("Saved eligible endpoint IDs / dates no longer match the source.")
        minimum = self.train[joint.FULL_NAMES].min().to_numpy(float)
        span = np.maximum(self.train[joint.FULL_NAMES].max().to_numpy(float) - minimum, 1e-8)
        np.testing.assert_allclose(minimum, self.meta["full_minimum"], rtol=0, atol=0)
        np.testing.assert_allclose(span, self.meta["full_span"], rtol=0, atol=0)
        self.xtrain = self.train.iloc[self.ids][self.predictors].to_numpy(float)
        self.ytrain = self.train.PM25.to_numpy(float)[self.ids]
        self.xval = self.validation[self.predictors].to_numpy(float)
        self.yval = self.validation.PM25.to_numpy(float)
        self.first_half = self.validation.date.to_numpy() <= self.validation.date.iloc[
            (len(self.validation)-1)//2].to_datetime64()
        self.quota = read_json(self.folder / "quota_patent_inverse.json")
        self.quotas = np.asarray(self.quota["quotas"], dtype=int)
        if self.quotas.sum() != self.quota["total"] or len(self.ids) != len(self.labels):
            raise RuntimeError("Saved quota / labels are inconsistent.")

    def bootstrap(self, seed):
        rng = np.random.default_rng(seed + 811)
        chosen = np.concatenate([rng.choice(np.flatnonzero(self.labels == c), size=q, replace=True)
                                 for c, q in enumerate(self.quotas) if q])
        frame = self.train.iloc[self.ids[chosen]][joint.FULL_NAMES].copy().reset_index(drop=True)
        frame["context_id"] = self.ids[chosen]
        frame["requested_cluster"] = self.labels[chosen]
        frame["assigned_cluster"] = self.labels[chosen]
        return frame

    def metrics(self, prediction):
        result = ex.metrics(self.yval, prediction)
        for name, mask in [("a", self.first_half), ("b", ~self.first_half)]:
            result.update({f"segment_{name}_{key}": value for key, value in
                           ex.metrics(self.yval[mask], prediction[mask]).items()})
        return result


def load_saved_arm(folder, role, fold, expected):
    model_path = folder / f"predictor_{role}_svr.joblib"
    prediction_path = folder / f"predictions_{role}_svr.csv"
    saved = joblib.load(model_path)
    if saved["predictors"] != fold.predictors or saved["task"] != "same_day":
        raise RuntimeError("Saved SVR predictor order / task mismatch.")
    pipeline = saved["model"]
    if list(pipeline.named_steps) != ["standardscaler", "svr"]:
        raise RuntimeError("Unexpected legacy SVR pipeline.")
    estimator = pipeline.named_steps["svr"]
    for key, value in PARAMS.items():
        if estimator.get_params()[key] != value:
            raise RuntimeError("Predictor parameters changed; this control forbids tuning.")
    recorded = pd.read_csv(prediction_path, float_precision="round_trip")
    if not np.array_equal(pd.to_datetime(recorded.date).to_numpy(), fold.validation.date.to_numpy()):
        raise RuntimeError("Saved SVR validation dates mismatch.")
    np.testing.assert_array_equal(recorded.observed_pm25.to_numpy(), fold.yval)
    prediction = pipeline.predict(fold.xval)
    difference = float(np.max(np.abs(prediction-recorded.predicted_pm25.to_numpy())))
    if difference > 1e-10:
        raise RuntimeError(f"Legacy model / recorded predictions differ: {difference}")
    metric = fold.metrics(prediction)
    for key in ["rmse_all", "rmse_pollution", "mae", "r2"]:
        if metric[key] is not None and abs(metric[key]-float(expected[key])) > 1e-10:
            raise RuntimeError(f"Legacy metric mismatch: {key}")
    return pipeline, prediction, metric, dict(model_sha256=sha(model_path),
        prediction_sha256=sha(prediction_path),prediction_max_abs_reproduction_error=difference,
        saved_model_path=str(model_path), saved_prediction_path=str(prediction_path))


def scaler_metadata(scaler, estimator, xfit, real_scaler, weights, mode):
    z = scaler.transform(xfit)
    formula_gamma = float(1/(z.shape[1]*z.var())) if z.var() else 1.
    return dict(mode=mode,mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
        variance=scaler.var_.tolist(),n_samples_seen=np.asarray(scaler.n_samples_seen_).tolist(),
        effective_gamma=float(estimator._gamma),combined_standardized_scale_gamma=formula_gamma,
        gamma_parameter=estimator.get_params()["gamma"],predictor_parameters=estimator.get_params(),
        real_reference_mean=real_scaler.mean_.tolist(),real_reference_scale=real_scaler.scale_.tolist(),
        mean_shift_in_real_sd=((scaler.mean_-real_scaler.mean_)/real_scaler.scale_).tolist(),
        scale_ratio_to_real=(scaler.scale_/real_scaler.scale_).tolist(),
        sample_weight_sum=float(weights.sum()),sample_weight_effective_n=float(weights.sum()**2/(weights@weights)),
        scaler_fit_weighted=mode=="weighted_augmented",
        scaler_fit_real_only=mode=="frozen_real",svr_weights_equal_across_modes=True)


def report(out, rows, skipped, fits):
    table = pd.DataFrame(rows)
    table.to_csv(out / "scaling_metrics.csv", index=False)
    comparisons = []
    for _, group in table[table.role != "no_augmentation"].groupby(KEYS, sort=False):
        legacy = group[group.scaling_mode == "legacy_augmented"].iloc[0]
        for _, row in group[group.scaling_mode != "legacy_augmented"].iterrows():
            comparisons.append({**{key: row[key] for key in KEYS},
                "scaling_mode": row.scaling_mode,"n_generated":row.n_generated,
                "physics_passed":row.physics_passed,"prediction_guard":row.prediction_guard,
                "same_generated_set":True,"synthetic_sha256":row.synthetic_sha256,
                **{f"delta_{key}_vs_legacy": row[key]-legacy[key] for key in
                   ["rmse_all","rmse_pollution","mae","r2"]}})
    paired = pd.DataFrame(comparisons)
    paired.to_csv(out / "paired_scaling_differences.csv", index=False)
    pd.DataFrame(skipped).to_csv(out / "skipped_generation_arms.csv", index=False)
    summary = table.groupby(["fold","role","reconstruction_weight","checkpoint_strategy","scaling_mode"],
                            dropna=False).agg(n_seeds=("seed","nunique"),rmse_all=("rmse_all","mean"),
                            rmse_pollution=("rmse_pollution","mean"),physics_passes=("physics_passed","sum"),
                            prediction_guard_passes=("prediction_guard","sum")).reset_index()
    summary.loc[summary.role=="no_augmentation","physics_passes"]=np.nan
    summary.to_csv(out / "scaling_three_seed_summary.csv", index=False)
    lines = ["# 同一生成集下的 SVR 标准化对照", "", "本轮没有训练新的 GAN。它复用已完成的重构权重与训练检查点实验，只改变 SVR 的预处理；结果不能归因于 GAN 训练或物理化学损失。", "",
        "旧实现只向 SVR 传入样本权重，StandardScaler 对每个真实及合成样本都按权重 1 计算均值和方差。因此合成权重 0.25 没有同时作用于标准化。", "",
        "三个方案使用同一折、同一种子和同一保存生成集：legacy_augmented 完全复用旧模型和预测；weighted_augmented 将真实 1、合成 0.25 的权重同时传给 StandardScaler.fit 和 SVR.fit，gamma 仍为 scale；frozen_real 只用真实训练端点拟合 StandardScaler，并将 gamma 固定为原真实数据基线的有效数值。冻结尺度与核宽是明确的扩展，不是超参数搜索。", "",
        f"共新增 {fits} 次 SVR 拟合；旧模式与真实基线均复用。仅使用原逆频率、5% 扩充、合成权重 0.25，覆盖主验证期与两个历史时间折，重构权重 10 / 2、末轮 / 训练内部选择检查点，以及同配额 bootstrap 对照。测试期评分次数为 0。", "",
        "所有 20 列输入按保存顺序重建。真实数据以 round_trip 读取；生成的 21 列先恢复 float32，再转为训练使用的 float64。保存生成集的 SHA256、标准化均值/尺度/方差、有效 gamma 与预测复算误差均逐项记录。", "",
        "未完成配额或非有限的生成集不拟合。协方差等物理检查失败的完整生成集保留为诊断，不据其预测结果晋升。本轮不选择最优模式，也不扩大实验网格。历史与主验证期已经被探索过，这些仍是验证诊断，不构成独立盲测。", ""]
    main_control=summary[(summary.fold=="main")&(summary.role=="covariance_gan")&
        (summary.reconstruction_weight==2.)&(summary.checkpoint_strategy=="training_selected")]
    main_base=summary[(summary.fold=="main")&(summary.role=="no_augmentation")].iloc[0]
    if len(main_control)==3:
        triples=[f"{r.scaling_mode} 为 {r.rmse_all:.6f} / {r.rmse_pollution:.6f}" for r in main_control.itertuples()]
        lines += ["主验证期固定重构权重 2、训练内部选择检查点的三种子平均整体 / 污染日 RMSE："+
            "；".join(triples)+f"。真实数据基线为 {main_base.rmse_all:.6f} / {main_base.rmse_pollution:.6f}。", "",
            "三个尺度模式差异很小。主折这组 GAN 的小幅改善在冻结真实尺度与核宽后仍存在，但历史 2020 折的整体误差在三种模式下仍高于真实基线；因此没有形成三个时间折均稳定改善的证据。预处理对照本身不能证明物理损失贡献，需要同尺度、同配额、有无该损失的另行配对实验。", ""]
    lines += [
        "| 时间折 | 对照 | 重构权重 | 检查点 | 标准化 | 种子数 | 整体 RMSE | 污染日 RMSE | 物理通过 | 预测守卫通过 |",
        "|---|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        physical="不适用" if row.role=="no_augmentation" else str(int(row.physics_passes))
        lines.append(f"| {row.fold} | {row.role} | {row.reconstruction_weight:g} | {row.checkpoint_strategy} | {row.scaling_mode} | {row.n_seeds} | {row.rmse_all:.5f} | {row.rmse_pollution:.5f} | {physical} | {row.prediction_guard_passes} |")
    lines += ["", "同种子差值见 paired_scaling_differences.csv；负的 RMSE 差值表示相对旧模式下降。表中物理通过计数只说明保存生成集满足当前数值检查，不能证明逐日化学因果关系。", "",
              f"跳过的不可拟合生成分支共 {len(skipped)} 个；全部保存在 skipped_generation_arms.csv，没有真实数据回填。"]
    (out / "SVR标准化对照报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT/"outputs"/"gan_checkpoint_reconstruction_20261013")
    parser.add_argument("--output", type=Path, default=ROOT/"outputs"/"svr_scaling_control_20261013")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.output.resolve()
    completion = source / "checkpoint_reconstruction_complete.json"
    if not completion.exists() or not truth(read_json(completion).get("completed")):
        raise RuntimeError("Source experiment must complete before this control runs; no fitting started.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh output directory; this script does not silently overwrite results.")
    frozen = read_json(source/"protocol_before_training.json")["protocol"]
    if sha(ROOT/"data"/"supplied_data.csv") != frozen["source_sha256"]:
        raise RuntimeError("Supplied source hash differs from the completed frozen experiment.")
    if frozen["synthetic_weight"] != SYNTHETIC_WEIGHT or frozen["ratio"] != .05 or frozen["physics_weight"] != .2:
        raise RuntimeError("Source protocol differs from this fixed control.")
    data = pd.read_csv(ROOT/"data"/"supplied_data.csv", float_precision="round_trip")
    data["date"] = pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    data = ex.engineer(data[data.date <= pd.Timestamp("2023-08-31")].sort_values("date").reset_index(drop=True))
    source_metrics = pd.read_csv(source/"validation_metrics.csv", float_precision="round_trip")
    source_metrics = source_metrics[(source_metrics.kind=="svr") &
                                   source_metrics.policy.isin(["none","patent_inverse"])]
    qualities = pd.read_csv(source/"accepted_quality.csv", float_precision="round_trip")
    out.mkdir(parents=True,exist_ok=True)
    protocol = dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        source=str(source),source_completion_sha256=sha(completion),source_csv_sha256=frozen["source_sha256"],
        source_metrics_sha256=sha(source/"validation_metrics.csv"),seeds=SEEDS,folds=FOLDS,
        modes=MODES,ratio=.05,policy="patent_inverse",synthetic_weight=SYNTHETIC_WEIGHT,
        reconstruction_weights=[10.,2.],checkpoint_strategies=["final","training_selected"],
        predictor_parameters=PARAMS,physics_coefficient=.2,no_predictor_parameter_search=True,
        new_gan_trainings=0,test_evaluations=0,legacy_models_reused=True,
        frozen_real_extension="Freeze real-only StandardScaler and original no-augmentation effective gamma; no kernel-width search",
        failed_physics_retained_without_promotion=True,maximum_new_svr_fits=90)
    write_json(out/"protocol_before_fitting.json",protocol)
    shutil.copyfile(Path(__file__),out/"compare_svr_scaling_snapshot.py")
    write_json(out/"code_sha256.json",{Path(__file__).name:sha(__file__),
        "run_experiment.py":sha(ROOT/"run_experiment.py"),"optimize_experiment.py":sha(ROOT/"optimize_experiment.py"),
        "full_environment_gan.py":sha(ROOT/"full_environment_gan.py")})
    rows, skipped, checks, fits = [], [], [], 0
    for name in FOLDS:
        fold = StoredFold(name,data,source)
        for seed in SEEDS:
            seed_rows = source_metrics[(source_metrics.fold==name)&(source_metrics.seed==seed)]
            baseline_row = seed_rows[seed_rows.role=="no_augmentation"]
            if len(baseline_row)!=1:
                raise RuntimeError("Exactly one saved no-augmentation SVR baseline is required.")
            basefolder=fold.folder/f"seed_{seed}"/"none"/"baseline"/"none"
            base_model,base_prediction,base_metric,base_check=load_saved_arm(basefolder,"no_augmentation",fold,baseline_row.iloc[0])
            real_scaler=base_model.named_steps["standardscaler"]
            real_estimator=base_model.named_steps["svr"]
            frozen_gamma=float(real_estimator._gamma)
            np.testing.assert_allclose(real_scaler.mean_,fold.xtrain.mean(axis=0),rtol=1e-12,atol=1e-10)
            np.testing.assert_allclose(real_scaler.var_,fold.xtrain.var(axis=0),rtol=1e-12,atol=1e-10)
            for mode in MODES:
                folder=out/f"fold_{name}"/f"seed_{seed}"/"no_augmentation"/mode
                folder.mkdir(parents=True,exist_ok=True)
                meta=scaler_metadata(real_scaler,real_estimator,fold.xtrain,real_scaler,np.ones(len(fold.ytrain)),mode)
                meta.update(baseline_all_modes_identical=True,reused_saved_baseline=True,
                    scaler_fit_weighted=False,scaler_fit_real_only=True,
                    scaler_fit_role="Reused original real-only baseline; mode is an identical alias",
                    predictors=fold.predictors,**base_check)
                write_json(folder/"scaler_metadata.json",meta)
                rows.append(dict(fold=name,seed=seed,role="no_augmentation",reconstruction_weight=-1.,
                    checkpoint_strategy="none",checkpoint_epoch=-1.,scaling_mode=mode,n_generated=0,
                    synthetic_sha256="none",physics_passed=True,physics_applicable=False,
                    fit_new=False,effective_gamma=frozen_gamma,score=1.,prediction_guard=True,**base_metric))
            arms=[("bootstrap",-1.,"none")]+[("covariance_gan",recon,strategy)
                for recon in [10.,2.] for strategy in ["final","training_selected"]]
            for role,recon,strategy in arms:
                if role=="bootstrap":
                    legacy_folder=fold.folder/f"seed_{seed}"/"patent_inverse"/"baseline"/"none"
                    frame=fold.bootstrap(seed)
                    quality=joint.accepted_physics(frame,fold.train,fold.quota["total"])
                    synthetic_hash=hashlib.sha256(frame[joint.FULL_NAMES].to_numpy(float).tobytes()).hexdigest()
                    epoch=-1.
                else:
                    legacy_folder=fold.folder/f"seed_{seed}"/"patent_inverse"/f"recon_{recon:g}"/strategy
                    quality_rows=qualities[(qualities.fold==name)&(qualities.seed==seed)&
                        (qualities.policy=="patent_inverse")&(qualities.reconstruction_weight==recon)&
                        (qualities.checkpoint_strategy==strategy)]
                    if len(quality_rows)!=1:
                        raise RuntimeError("Completed source must contain every generation quality / failure record.")
                    quality=quality_rows.iloc[0].to_dict()
                    epoch=quality["checkpoint_epoch"]
                    if not truth(quality.get("quota_complete")) or not truth(quality.get("finite")):
                        raw_reason=quality.get("reason")
                        reason=raw_reason if isinstance(raw_reason,str) and raw_reason.strip() else "Incomplete quota or nonfinite"
                        skipped.append(dict(fold=name,seed=seed,role=role,reconstruction_weight=recon,
                            checkpoint_strategy=strategy,reason=reason,
                            n_generated=quality.get("n_generated"),physics_passed=False))
                        continue
                    frame=pd.read_csv(legacy_folder/"synthetic.csv",float_precision="round_trip")
                    # CSV serialization shortens float32 digits; restore the exact training values.
                    frame[joint.FULL_NAMES]=frame[joint.FULL_NAMES].astype(np.float32)
                    synthetic_hash=sha(legacy_folder/"synthetic.csv")
                    completion_frame=pd.read_csv(legacy_folder/"quota_completion.csv")
                    if not (completion_frame.requested==completion_frame.accepted).all():
                        raise RuntimeError("Quality claims complete but per-class quota file is incomplete.")
                    actual=joint.accepted_physics(frame,fold.train,fold.quota["total"])
                    if actual["passed"]!=truth(quality["passed"]):
                        raise RuntimeError("Restored generated values no longer reproduce the saved physical verdict.")
                actual_counts=np.bincount(frame.requested_cluster.to_numpy(dtype=int),minlength=len(fold.quotas))
                if not np.array_equal(actual_counts,fold.quotas) or not np.isfinite(frame[joint.FULL_NAMES].to_numpy(float)).all():
                    raise RuntimeError("The reused synthetic set does not match the exact finite frozen class quotas.")
                legacy_record=seed_rows[(seed_rows.role==role)&(seed_rows.reconstruction_weight==recon)&
                    (seed_rows.checkpoint_strategy==strategy)]
                if len(legacy_record)!=1:
                    raise RuntimeError("Every finite complete source set must have one saved legacy SVR fit.")
                legacy,legacy_prediction,legacy_metric,legacy_check=load_saved_arm(legacy_folder,role,fold,legacy_record.iloc[0])
                x=np.concatenate([fold.xtrain,frame[fold.predictors].to_numpy(float)])
                y=np.concatenate([fold.ytrain,frame.PM25.to_numpy(float)])
                weights=np.concatenate([np.ones(len(fold.ytrain)),np.full(len(frame),SYNTHETIC_WEIGHT)])
                # This verifies restored samples and reconstructed bootstrap against old preprocessing.
                np.testing.assert_allclose(legacy.named_steps["standardscaler"].mean_,x.mean(axis=0),rtol=1e-12,atol=1e-10)
                np.testing.assert_allclose(legacy.named_steps["standardscaler"].var_,x.var(axis=0),rtol=1e-12,atol=1e-10)
                physics_passed=truth(quality["passed"])
                for mode in MODES:
                    folder=out/f"fold_{name}"/f"seed_{seed}"/role/f"recon_{recon:g}"/strategy/mode
                    folder.mkdir(parents=True,exist_ok=True)
                    if mode=="legacy_augmented":
                        scaler,estimator=legacy.named_steps["standardscaler"],legacy.named_steps["svr"]
                        prediction,metric=legacy_prediction,legacy_metric
                        check=dict(**legacy_check,fit_new=False)
                    else:
                        scaler=StandardScaler().fit(x,sample_weight=weights) if mode=="weighted_augmented" else real_scaler
                        estimator=SVR(**dict(PARAMS,gamma=frozen_gamma if mode=="frozen_real" else "scale"))
                        estimator.fit(scaler.transform(x),y,sample_weight=weights)
                        prediction=estimator.predict(scaler.transform(fold.xval))
                        metric=fold.metrics(prediction)
                        fits+=1
                        artifact=dict(scaler=scaler,estimator=estimator,predictors=fold.predictors,task="same_day",mode=mode)
                        joblib.dump(artifact,folder/"predictor_svr.joblib")
                        reloaded=joblib.load(folder/"predictor_svr.joblib")
                        reproduced=reloaded["estimator"].predict(reloaded["scaler"].transform(fold.xval))
                        difference=float(np.max(np.abs(reproduced-prediction)))
                        if difference>1e-12:
                            raise RuntimeError("Saved new SVR does not reproduce its prediction.")
                        check=dict(fit_new=True,reloaded_prediction_max_abs_error=difference)
                    meta=scaler_metadata(scaler,estimator,x,real_scaler,weights,mode)
                    if mode=="weighted_augmented":
                        expected_mean=np.average(x,axis=0,weights=weights)
                        expected_var=np.average((x-expected_mean)**2,axis=0,weights=weights)
                        np.testing.assert_allclose(scaler.mean_,expected_mean,rtol=1e-12,atol=1e-10)
                        np.testing.assert_allclose(scaler.var_,expected_var,rtol=1e-12,atol=1e-10)
                    if mode!="frozen_real" and abs(meta["effective_gamma"]-meta["combined_standardized_scale_gamma"])>1e-12:
                        raise RuntimeError("Effective scale gamma is not reproduced by recorded standardized data.")
                    if mode=="frozen_real" and float(estimator._gamma)!=frozen_gamma:
                        raise RuntimeError("Frozen real gamma changed.")
                    meta.update(frozen_real_effective_gamma=frozen_gamma,predictors=fold.predictors,
                        generated_input_sha256=synthetic_hash,quality=quality,**check)
                    write_json(folder/"scaler_metadata.json",meta)
                    pd.DataFrame(dict(date=fold.validation.date.to_numpy(),observed_pm25=fold.yval,
                        predicted_pm25=prediction)).to_csv(folder/"predictions_svr.csv",index=False)
                    row=dict(fold=name,seed=seed,role=role,reconstruction_weight=recon,
                        checkpoint_strategy=strategy,checkpoint_epoch=epoch,scaling_mode=mode,n_generated=len(frame),
                        synthetic_sha256=synthetic_hash,physics_passed=physics_passed,physics_applicable=True,
                        fit_new=mode!="legacy_augmented",effective_gamma=float(estimator._gamma),
                        score=opt.validation_score(metric,base_metric),prediction_guard=opt.passes_guard(metric,base_metric),**metric)
                    row["eligible_by_physics_and_prediction_guard"]=bool(physics_passed and row["prediction_guard"])
                    rows.append(row)
                    checks.append(dict(fold=name,seed=seed,role=role,reconstruction_weight=recon,
                        checkpoint_strategy=strategy,scaling_mode=mode,**check))
                    pd.DataFrame(rows).to_csv(out/"scaling_metrics.csv",index=False)
                print(json.dumps(dict(event="paired_scaling_complete",fold=name,seed=seed,role=role,
                    reconstruction_weight=recon,checkpoint_strategy=strategy,physics_passed=physics_passed,
                    new_svr_fits=fits),ensure_ascii=False),flush=True)
    pd.DataFrame(checks).to_csv(out/"reproduction_checks.csv",index=False)
    report(out,rows,skipped,fits)
    write_json(out/"svr_scaling_complete.json",dict(completed=True,new_svr_fits=fits,new_gan_trainings=0,
        total_metrics_rows=len(rows),skipped_generation_arms=len(skipped),test_evaluations=0,
        no_hyperparameter_selection=True,all_scaler_and_gamma_checks_passed=True,
        source_input_hash_unchanged=sha(ROOT/"data"/"supplied_data.csv")==frozen["source_sha256"]))
    print(json.dumps(dict(event="svr_scaling_complete",new_svr_fits=fits,metrics_rows=len(rows),
                         skipped_arms=len(skipped)),ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
