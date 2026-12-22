"""Frozen .20 feature-filter GAN comparison; preserve original DI/RI gates.

This sequential GPU batch has 9 GANs, not a threshold search. The .20 choice
comes only from the preceding train-only covariance feasibility audit.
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
import full_environment_gan as joint
import run_full_environment_gan as suite
import gan_checkpoint_control as control
import class_consistency_training as training
from class_consistency_losses import APClassConsistency
import optimize_experiment as opt
import numpy as np
import pandas as pd
import torch
import joblib

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "outputs" / "class_consistency_20261013"
AUDIT = ROOT / "outputs" / "correlation_threshold_sensitivity_20261014"
BOOK = Path("E:/Wechatfiles/xwechat_files/LOCAL_USER/msg/file/2026-10/cities_长株潭_长沙_ctgan_imputed_anomaly.xlsx")
SEEDS = [42, 2026, 3407]
EPOCHS = [25, 30, 35, 40, 60, 80, 100]
PROFILE = "correlation_0.20"
METRIC_KEYS = ["fold", "seed", "profile", "checkpoint_strategy", "kind"]
QUALITY_KEYS = ["fold", "seed", "profile", "checkpoint_strategy"]
REFERENCE_KEYS = ["fold", "seed", "role", "kind"]
BOOTSTRAP_QUALITY_KEYS = ["fold", "seed", "profile", "role"]
SNAPSHOT_FILES = [Path(__file__).name, "class_consistency_training.py", "class_consistency_losses.py",
    "gan_checkpoint_control.py", "run_full_environment_gan.py", "full_environment_gan.py",
    "run_experiment.py", "physics.py", "optimization_utils.py", "optimize_experiment.py"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def dump_csv(rows, path):
    """Atomic replacement avoids truncated records during an interrupted fit."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def read_records(path, keys):
    if not Path(path).exists():
        return []
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.duplicated(keys).any():
        raise RuntimeError(f"Duplicate saved rows in {path}.")
    rows = frame.astype(object).where(pd.notna(frame), None).to_dict("records")
    for row in rows:
        row["seed"] = int(row["seed"])
        if row.get("checkpoint_epoch") is not None:
            row["checkpoint_epoch"] = int(row["checkpoint_epoch"])
    return rows


def key_for(row, names):
    return tuple(row[name] for name in names)


def replace_record(rows, row, keys):
    matching = [i for i, old in enumerate(rows) if key_for(old, keys) == key_for(row, keys)]
    if len(matching) > 1:
        raise RuntimeError("Duplicate in-memory record.")
    if matching:
        rows[matching[0]] = row
    else:
        rows.append(row)


def load_generated_csv(path):
    frame = pd.read_csv(path, float_precision="round_trip")
    # The generator emits F32. Restore it after CSV parsing for exact saved
    # covariance/model replay, rather than silently creating new F64 values.
    for name in joint.FULL_NAMES:
        frame[name] = frame[name].astype(np.float32)
    return frame


def load_data_for_prediction(source):
    # Only evaluation labels through the existing validation cutoff are loaded;
    # the previously exposed old-test period never enters this batch.
    dates = pd.read_csv(source, usecols=["Date"])
    parsed = pd.to_datetime(dates.Date.astype(str), format="%Y%m%d")
    assert parsed.is_monotonic_increasing and not parsed.duplicated().any()
    n = int((parsed <= pd.Timestamp("2023-08-31")).sum())
    data = pd.read_csv(source, nrows=n, float_precision="round_trip")
    data["date"] = pd.to_datetime(data.Date.astype(str), format="%Y%m%d")
    assert data.date.max() <= pd.Timestamp("2023-08-31")
    return ex.engineer(data)


def check_old_quality(existing, current):
    for key in ["checkpoint_epoch", "n_generated", "quota_complete", "finite", "passed"]:
        if existing.get(key) != current.get(key):
            raise RuntimeError(f"Resume quality mismatch: {key}.")
    for key in ["corr_pm_di", "corr_pm_ri_proxy", "generated_pm_mean", "generated_pm_std"]:
        old, new = existing.get(key), current.get(key)
        if old is None or new is None:
            if old is not new:
                raise RuntimeError(f"Resume quality mismatch: {key}.")
        else:
            np.testing.assert_allclose(float(old), float(new), rtol=1e-12, atol=1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "correlation_threshold_gan_20261014")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    source = ROOT / "data" / "supplied_data.csv"
    old_protocol = opt.read_json(OLD / "protocol_before_training.json")["protocol"]
    audit_complete = opt.read_json(AUDIT / "analysis_complete.json")
    assert audit_complete["completed"] and audit_complete["new_ap_fits"] == 6
    assert opt.read_json(AUDIT / "threshold_sensitivity_verification.json")["passed"]
    audit_summary = pd.read_csv(AUDIT / "threshold_sensitivity_summary.csv", float_precision="round_trip")
    evidence = audit_summary[audit_summary.correlation_threshold == .20]
    assert len(evidence) == 3 and (evidence.quota_exact_class_moments_U >= 0).all()
    assert sha(source) == old_protocol["source_csv_sha256"] == audit_complete["source_csv_sha256"]
    cfg = dict(old_protocol["generator_base_config"], profile=PROFILE, correlation_threshold=.20,
        reconstruction_weight=2., moment_weight=5., physics_weight=.2,
        class_consistency_weight=100., within_class_weight=.1, class_margin_fraction=.25)
    protocol = dict(seeds=SEEDS, folds=suite.FOLDS, profile=PROFILE, generator_base_config=cfg,
        correlation_threshold=.20, original_correlation_reference=.30, imbalance_trigger=.6,
        choice_source="Train-only 0.20/0.25/0.30 audit; 0.20 all-fold exact-class-moment covariance upper bounds nonnegative",
        choice_does_not_use_validation_RMSE=True, prior_audit_bounds_nonnegative_not_full_joint_feasibility=True,
        prior_audit_sha256={name: sha(AUDIT/name) for name in ["protocol_before_analysis.json", "threshold_sensitivity_summary.csv", "threshold_sensitivity_verification.json"]},
        policy="capped_inverse", cap_multiplier=3., ratio=.05, synthetic_weight=.25,
        n_new_gans=9, n_new_ap_preparation_fits=3, maximum_new_GAN_prediction_fits=54,
        new_matched_bootstrap_prediction_fits=27, maximum_total_new_prediction_fits=81,
        checkpoint_candidates=EPOCHS, primary="Fixed epoch100 original DI/RI loss and final direction gates",
        secondary="A-only qualification+lowest reconstruction1+moments5; B never reselects",
        class_margin_rule="min(.5*p10(positive eligible real requested-vs-runnerup gap), .25*exemplar separation)",
        class_margin_targets_training_only=True, class_margin_calibrated_separately_per_new_0_20_fold=True,
        original_global_moment_weight=5., original_physics_weight=.2,
        original_physics_reference="Quota distribution, DI<=0 and RI>=0; no natural-reference replacement",
        no_natural_reference_loss=True, no_sparse_chemical_means_loss=True,
        primary_prediction_eligibility="Complete class quotas and finite; physical-sign failures fit diagnostically and never count as eligible candidates",
        fixed_predictors="Original RF/HGB/SVR, same20 contemporaneous environmental inputs and same-day cohort",
        prior_0_30_class_and_moments_gan_rows=54, prior_0_30_class_and_moments_quality_rows=18,
        prior_noaug_bootstrap_context_rows=54, noaug_reference="27 reused direct same-input/cohort paired baseline rows",
        bootstrap_reference="27 new matched0.20 quota bootstrap prediction fits, synthetic weight.25, same real endpoint pool",
        old_bootstrap_reference="Context only: old0.30 AP quotas differ from new0.20 quotas",
        no_old_test_scoring=True, no_validation_used_for_GAN_training_AP_margin_or_checkpoint_selection=True,
        source_csv_sha256=sha(source), original_xlsx_sha256=sha(BOOK),
        prior_protocol_sha256=sha(OLD / "protocol_before_training.json"),
        limitations=["Explicit forced augmentation extension; B<0.6 unchanged",
            "0.20 is chosen after train-only audit; exploratory optimization rather than fresh blind confirmation",
            "RI=NO2+MDA8 proxy and covariance signs are population priors",
            "Changing the filter changes AP classes, quotas, and train-only margin calibration together",
            "Shared hard PM upper bound makes peak soft loss zero",
            "Repeated existing validation periods; no independent test/generalization claim"])
    frozen = out / "protocol_before_training.json"
    if frozen.exists():
        if not args.resume:
            raise FileExistsError("Use --resume for this fixed protocol or select a new output.")
        if opt.read_json(frozen)["protocol"] != protocol:
            raise RuntimeError("Frozen settings or source evidence changed.")
    else:
        ex.dump_json(frozen, dict(timestamp=timestamp(), protocol=protocol))
    snapshot = out / "code_snapshot"
    if snapshot.exists():
        saved_hashes = opt.read_json(out / "code_sha256.json")
        for filename in SNAPSHOT_FILES:
            if sha(ROOT/filename) != saved_hashes[filename] or sha(snapshot/filename) != saved_hashes[filename]:
                raise RuntimeError(f"Code changed during frozen resume: {filename}.")
    else:
        snapshot.mkdir()
        for filename in SNAPSHOT_FILES:
            shutil.copyfile(ROOT/filename, snapshot/filename)
        ex.dump_json(out / "code_sha256.json", {p.name: sha(p) for p in snapshot.iterdir()})

    def event(name, **values):
        with (out / "progress.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(timestamp=timestamp(), event=name, **values), ensure_ascii=False) + "\n")
        print(name + " " + json.dumps(values, ensure_ascii=False), flush=True)

    old_references = pd.read_csv(OLD / "reference_metrics.csv", float_precision="round_trip")
    assert len(old_references) == 54 and not old_references.duplicated(REFERENCE_KEYS).any()
    noaug_references = old_references[old_references.role == "no_augmentation"].copy()
    assert len(noaug_references) == 27
    noaug_references["profile"] = PROFILE
    noaug_references["reference_reused"] = True
    noaug_references["reference_source_batch"] = str(OLD)
    saved_references = read_records(out / "reference_metrics.csv", REFERENCE_KEYS)
    saved_bootstrap_references = [r for r in saved_references if r["role"] == "bootstrap"]
    reference_rows = noaug_references.to_dict("records") + saved_bootstrap_references
    dump_csv(reference_rows, out / "reference_metrics.csv")
    prior_metrics = pd.read_csv(OLD / "validation_metrics.csv", float_precision="round_trip")
    prior_quality = pd.read_csv(OLD / "accepted_quality.csv", float_precision="round_trip")
    prior_metrics = prior_metrics[prior_metrics.profile == "class_and_moments"].copy()
    prior_quality = prior_quality[prior_quality.profile == "class_and_moments"].copy()
    assert len(prior_metrics) == 54 and len(prior_quality) == 18
    for frame, filename in [(old_references, "old_reference_context.csv"), (prior_metrics, "reference_gan_metrics.csv"), (prior_quality, "reference_gan_quality.csv")]:
        frame["reference_source_batch"] = str(OLD)
        frame.to_csv(out / filename, index=False)
    ex.dump_json(out / "reference_source_hashes.json", {name: sha(OLD/name) for name in ["reference_metrics.csv", "validation_metrics.csv", "accepted_quality.csv"]})
    metrics = read_records(out / "validation_metrics.csv", METRIC_KEYS)
    qualities = read_records(out / "accepted_quality.csv", QUALITY_KEYS)
    bootstrap_qualities = read_records(out / "bootstrap_quality.csv", BOOTSTRAP_QUALITY_KEYS)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training.DENSE_CANDIDATE_EPOCHS = list(EPOCHS)
    data = load_data_for_prediction(source)
    checks, calibrations = [], []
    for name in suite.FOLDS:
        event("fold_preparation_started", fold=name)
        fold = suite.Fold(name, data, cfg, out / f"fold_{name}", device)
        total = round(len(fold.ids) * .05)
        quotas = fold.quotas("capped_inverse", total)
        expected_folder = AUDIT / f"fold_{name}" / "threshold_0.20"
        expected = opt.read_json(expected_folder / "analysis.json")
        prep = opt.read_json(fold.folder / "fold_preprocessing.json")
        assert prep["selection"] == expected["selection"] and prep["clustering"] == expected["clustering"], name
        np.testing.assert_array_equal(fold.counts, expected["clustering"]["counts"])
        np.testing.assert_array_equal(quotas, expected["quotas"])
        np.testing.assert_array_equal(np.bincount(fold.labels), expected["eligible_counts"])
        expected_centers = pd.read_csv(expected_folder / "cluster_centers.csv", float_precision="round_trip")
        np.testing.assert_array_equal(fold.centers[joint.FULL_NAMES].to_numpy(float), expected_centers[joint.FULL_NAMES].to_numpy(float))
        expected_inventory = pd.read_csv(expected_folder / "eligible_training_clusters.csv")
        np.testing.assert_array_equal(fold.ids, expected_inventory.endpoint_id.to_numpy(int))
        np.testing.assert_array_equal(fold.labels, expected_inventory.cluster.to_numpy(int))
        # Full predictor normalization and train/validation cohorts are unchanged
        # by the selected AP input subset, so the existing noaug reference applies.
        old_prep = opt.read_json(OLD / f"fold_{name}" / "fold_preprocessing.json")
        for field in ["train_end", "validation_end", "n_train", "n_eligible", "n_validation", "full_minimum", "full_span", "primitives", "predictors"]:
            assert prep[field] == old_prep[field], (name, field)
        real = fold.train.iloc[fold.ids]
        assigned = ex.classify_generated(real, fold.selected, fold.centers, fold.cluster)
        mismatch = np.flatnonzero(assigned != fold.labels)
        if len(mismatch):
            ex.dump_json(fold.folder / "calibration_failure.json", dict(reason="Real AP labels do not match exact generator reassignment rule", mismatch_count=len(mismatch), endpoint_ids=fold.ids[mismatch].tolist()))
            raise RuntimeError(f"{name}: explicit real-label consistency failure; no training fallback.")
        # .30 calibrated gaps used double-precision exact classifier scores. Use
        # that same arithmetic for .20 margin calibration, independent of CUDA.
        env = (real[fold.selected].to_numpy(float) - np.asarray(fold.cluster["feature_minimum"])) / np.asarray(fold.cluster["feature_span"])
        center_env = (fold.centers[fold.selected].to_numpy(float) - np.asarray(fold.cluster["feature_minimum"])) / np.asarray(fold.cluster["feature_span"])
        env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-8)
        center_env /= np.maximum(np.linalg.norm(center_env, axis=1, keepdims=True), 1e-8)
        scores64 = np.exp(-.5*((real.PM25.to_numpy(float)[:, None]-fold.centers.PM25.to_numpy(float))/fold.cluster["sigma_y"])**2) * (env @ center_env.T)
        requested64 = scores64[np.arange(len(real)), fold.labels]
        scores64[np.arange(len(real)), fold.labels] = -np.inf
        gap64 = requested64 - scores64.max(1)
        positive64 = gap64[gap64 > 0]
        if not len(positive64) or not np.isfinite(gap64).all():
            ex.dump_json(fold.folder / "calibration_failure.json", dict(reason="No finite positive exact F64 real AP margin"))
            raise RuntimeError("Exact F64 calibration has no finite positive gap; no arbitrary fallback.")
        cap = .5 * float(np.quantile(positive64, .10))
        calibrated = APClassConsistency.from_fold(fold, margin=cap, margin_fraction=.25)
        calibration = dict(fold=name, margin_cap=cap, positive_gap_p10=float(np.quantile(positive64, .10)),
            positive_gap_count=len(positive64), total_real_endpoints=len(real), zero_or_negative_gap_count=int((gap64<=0).sum()),
            real_gap_quantiles={str(q): float(np.quantile(gap64, q)) for q in [0, .05, .10, .5, .9, 1]},
            adaptive_margins=calibrated.class_margins.cpu().tolist(), class_margin_fraction=.25,
            margin_source="Exact F64 eligible real training AP positive gaps, no validation/test",
            all_real_endpoints_match_AP_request=True, quota_covariance_upper_bound=expected["summary"]["quota_exact_class_moments_U"],
            U_nonnegative_not_complete_feasibility=True, original_B=fold.cluster["B"], original_trigger=fold.cluster["expansion_triggered"])
        ex.dump_json(fold.folder / "class_consistency_calibration.json", calibration)
        ex.dump_json(fold.folder / "quota_capped_inverse.json", dict(total=total, quotas=quotas.tolist(),
            ap_counts=fold.counts.tolist(), eligible_counts=np.bincount(fold.labels).tolist(), real_distribution=fold.real_diagnostics(quotas)))
        calibrations.append(calibration)
        checks.append(dict(fold=name, threshold_audit_selection_exact=True, clustering_exact=True,
            centers_exact=True, endpoint_labels_exact=True, quotas_exact=True, predictor_cohort_and_normalization_exact=True,
            real_endpoint_classifier_matching_fraction=1., audit_source_sha256=sha(expected_folder / "analysis.json")))
        ex.dump_json(out / "fold_preprocessing_reference_checks.json", checks)
        ex.dump_json(out / "training_only_margin_calibration.json", calibrations)
        del calibrated
        event("fold_prepared", fold=name, n_classes=len(fold.counts), total=total, B=fold.cluster["B"], margin_cap=cap)
        for seed in SEEDS:
            # Matching bootstrap separates the changed AP quotas from GAN
            # content. Its rare real-row resampling is an intentional control.
            bootstrap_folder = fold.folder / f"seed_{seed}" / "bootstrap" / "weight_0.25"
            bootstrap_folder.mkdir(parents=True, exist_ok=True)
            bootstrap_marker = bootstrap_folder / "generation_complete.json"
            if bootstrap_marker.exists():
                bootstrap_meta = opt.read_json(bootstrap_marker)
                assert bootstrap_meta["synthetic_sha256"] == sha(bootstrap_folder / "synthetic.csv")
                assert bootstrap_meta["quota_completion_sha256"] == sha(bootstrap_folder / "quota_completion.csv")
                bootstrap_frame = pd.read_csv(bootstrap_folder / "synthetic.csv", float_precision="round_trip")
            else:
                bootstrap_frame = fold.bootstrap(quotas, seed)
                bootstrap_frame.to_csv(bootstrap_folder / "synthetic.csv", index=False)
                pd.DataFrame(dict(cluster=np.arange(len(quotas)), requested=quotas, accepted=quotas, attempted=quotas)).to_csv(
                    bootstrap_folder / "quota_completion.csv", index=False)
                ex.dump_json(bootstrap_marker, dict(completed=True, synthetic_sha256=sha(bootstrap_folder / "synthetic.csv"),
                    quota_completion_sha256=sha(bootstrap_folder / "quota_completion.csv")))
            bootstrap_quality = dict(fold=name, seed=seed, profile=PROFILE, policy="capped_inverse", role="bootstrap",
                correlation_threshold=.20, synthetic_weight=.25, source_folder=str(bootstrap_folder),
                **joint.accepted_physics(bootstrap_frame, fold.train, total))
            old_boot_quality = next((r for r in bootstrap_qualities if key_for(r, BOOTSTRAP_QUALITY_KEYS) == key_for(bootstrap_quality, BOOTSTRAP_QUALITY_KEYS)), None)
            if old_boot_quality is not None:
                check_old_quality(old_boot_quality, bootstrap_quality)
            assert bootstrap_quality["quota_complete"] and bootstrap_quality["finite"]
            ex.dump_json(bootstrap_folder / "quality.json", bootstrap_quality)
            replace_record(bootstrap_qualities, bootstrap_quality, BOOTSTRAP_QUALITY_KEYS)
            dump_csv(bootstrap_qualities, out / "bootstrap_quality.csv")
            for kind in ["rf", "hgb", "svr"]:
                reference_base = dict(fold=name, seed=seed, policy="capped_inverse", role="bootstrap", kind=kind)
                existing_boot = next((r for r in reference_rows if key_for(r, REFERENCE_KEYS) == key_for(reference_base, REFERENCE_KEYS)), None)
                if existing_boot is not None:
                    for filename in [f"predictions_{kind}.csv", f"predictor_{kind}.joblib"]:
                        if not (bootstrap_folder / filename).exists():
                            raise RuntimeError(f"Saved bootstrap reference is missing artifact: {bootstrap_folder/filename}.")
                    continue
                result, prediction, model = fold.evaluate(kind, seed, bootstrap_frame, .25)
                baseline = noaug_references[(noaug_references.fold == name) & (noaug_references.seed == seed) &
                    (noaug_references.kind == kind)].iloc[0].to_dict()
                reference_row = dict(**reference_base, profile=PROFILE, correlation_threshold=.20, synthetic_weight=.25,
                    n_generated=len(bootstrap_frame), physics_passed=bootstrap_quality["passed"], reference_reused=False,
                    source_folder=str(bootstrap_folder), source_batch=str(out), reference_source_batch=str(out),
                    score=opt.validation_score(result, baseline), prediction_guard=opt.passes_guard(result, baseline), **result)
                pd.DataFrame(dict(date=fold.validation.date.to_numpy(), observed_pm25=fold.yval, predicted_pm25=prediction)).to_csv(
                    bootstrap_folder / f"predictions_{kind}.csv", index=False)
                joblib.dump(dict(model=model, predictors=joint.PREDICTORS, task="same_day"), bootstrap_folder / f"predictor_{kind}.joblib")
                replace_record(reference_rows, reference_row, REFERENCE_KEYS)
                dump_csv(reference_rows, out / "reference_metrics.csv")
            event("matched_bootstrap_complete", fold=name, seed=seed,
                n_generated=len(bootstrap_frame), physics_passed=bootstrap_quality["passed"])
            folder = fold.folder / f"seed_{seed}" / PROFILE
            use_cfg = dict(fold.cfg, class_margin_cap=cap, gan_class_probabilities=(quotas/quotas.sum()).tolist())
            if not (folder / "training_complete.json").exists():
                event("training_started", fold=name, seed=seed, profile=PROFILE)
                training.train_with_consistency(fold, quotas, use_cfg, seed, folder)
            else:
                event("completed_training_reused", fold=name, seed=seed, profile=PROFILE)
            complete = opt.read_json(folder / "training_complete.json")
            assert complete["epochs"] == 100 and complete["checkpoint_candidates"] == EPOCHS
            assert complete["class_consistency_weight"] == 100. and complete["within_class_weight"] == .1
            choice = opt.read_json(folder / "checkpoint_choice.json")
            cache = {}
            for strategy, epoch in [("final", 100), ("training_selected", choice["selected_epoch"])]:
                destination = folder / strategy
                destination.mkdir(parents=True, exist_ok=True)
                base = dict(fold=name, seed=seed, profile=PROFILE, policy="capped_inverse", role="covariance_gan",
                    correlation_threshold=.20, reconstruction_weight=2., physics_weight=.2, synthetic_weight=.25,
                    checkpoint_strategy=strategy, checkpoint_epoch=epoch, class_consistency_weight=100., within_class_weight=.1)
                marker = destination / "generation_complete.json"
                if epoch is None:
                    frame = None
                    q = dict(**base, n_generated=0, passed=False, finite=False, quota_complete=False,
                        selected_checkpoint_available=False, reason="No qualified A training checkpoint")
                    ex.dump_json(destination / "selection_failure.json", q)
                else:
                    if epoch not in cache:
                        if marker.exists():
                            generation_meta = opt.read_json(marker)
                            assert generation_meta["checkpoint_epoch"] == epoch
                            assert generation_meta["synthetic_sha256"] == sha(destination / "synthetic.csv")
                            assert generation_meta["quota_completion_sha256"] == sha(destination / "quota_completion.csv")
                            frame = load_generated_csv(destination / "synthetic.csv")
                            completion = pd.read_csv(destination / "quota_completion.csv")
                        else:
                            g, loaded_cfg = control.load_checkpoint(folder / "checkpoints" / f"epoch_{epoch:03d}.pt", fold)
                            if loaded_cfg != use_cfg:
                                raise RuntimeError("Saved checkpoint configuration disagrees with frozen protocol.")
                            frame, completion = joint.generate_fixed_set(g, fold.mapping, fold.context, fold.ids, fold.labels,
                                fold.counts, quotas, fold.selected, fold.centers, fold.cluster, loaded_cfg, seed, device)
                            del g
                        cache[epoch] = frame, completion
                    frame, completion = cache[epoch]
                    if not marker.exists():
                        frame.to_csv(destination / "synthetic.csv", index=False)
                        completion.to_csv(destination / "quota_completion.csv", index=False)
                        ex.dump_json(marker, dict(checkpoint_epoch=epoch, completed=True,
                            synthetic_sha256=sha(destination / "synthetic.csv"), quota_completion_sha256=sha(destination / "quota_completion.csv")))
                    else:
                        assert opt.read_json(marker)["synthetic_sha256"] == sha(destination / "synthetic.csv")
                    q = dict(**base, **joint.accepted_physics(frame, fold.train, total), selected_checkpoint_available=True)
                old_quality = next((r for r in qualities if key_for(r, QUALITY_KEYS) == key_for(q, QUALITY_KEYS)), None)
                if old_quality is not None:
                    check_old_quality(old_quality, q)
                replace_record(qualities, q, QUALITY_KEYS)
                dump_csv(qualities, out / "accepted_quality.csv")
                # Persisting quality does not skip missing fits on resume.
                if frame is not None and q["quota_complete"] and q["finite"]:
                    for kind in ["rf", "hgb", "svr"]:
                        metric_base = dict(**base, kind=kind)
                        existing_key = next((r for r in metrics if key_for(r, METRIC_KEYS) == key_for(metric_base, METRIC_KEYS)), None)
                        if existing_key is not None:
                            assert existing_key["checkpoint_epoch"] == epoch and existing_key["physics_passed"] == q["passed"]
                            for filename in [f"predictions_{kind}.csv", f"predictor_{kind}.joblib"]:
                                if not (destination / filename).exists():
                                    raise RuntimeError(f"Saved metric is missing its artifact: {destination/filename}.")
                            continue
                        same_epoch = next((r for r in metrics if r["fold"] == name and r["seed"] == seed and
                            r["profile"] == PROFILE and r["checkpoint_epoch"] == epoch and r["kind"] == kind), None)
                        if same_epoch is not None:
                            origin = folder / same_epoch["checkpoint_strategy"]
                            for filename in [f"predictions_{kind}.csv", f"predictor_{kind}.joblib"]:
                                shutil.copyfile(origin / filename, destination / filename)
                            row = dict(same_epoch, **metric_base, fit_reused=True, fit_reused_from_strategy=same_epoch["checkpoint_strategy"])
                        else:
                            result, prediction, model = fold.evaluate(kind, seed, frame, .25)
                            baseline = noaug_references[(noaug_references.fold == name) & (noaug_references.seed == seed) &
                                (noaug_references.kind == kind)].iloc[0].to_dict()
                            row = dict(**metric_base, n_generated=len(frame), physics_passed=q["passed"], fit_reused=False,
                                score=opt.validation_score(result, baseline), prediction_guard=opt.passes_guard(result, baseline), **result)
                            pd.DataFrame(dict(date=fold.validation.date.to_numpy(), observed_pm25=fold.yval,
                                predicted_pm25=prediction)).to_csv(destination / f"predictions_{kind}.csv", index=False)
                            joblib.dump(dict(model=model, predictors=joint.PREDICTORS, task="same_day"), destination / f"predictor_{kind}.joblib")
                        replace_record(metrics, row, METRIC_KEYS)
                        dump_csv(metrics, out / "validation_metrics.csv")
                event("generation_and_prediction_complete", fold=name, seed=seed, strategy=strategy, epoch=epoch,
                    n_generated=q["n_generated"], quota_complete=q["quota_complete"], physical_passed=q["passed"])
            event("profile_complete", fold=name, seed=seed, metric_rows=len(metrics), quality_rows=len(qualities))
        ex.dump_json(fold.folder / "fold_complete.json", dict(completed=True, new_gans=3, test_evaluations=0))
    assert len(qualities) == 18 and len({key_for(r, QUALITY_KEYS) for r in qualities}) == 18
    assert len({key_for(r, METRIC_KEYS) for r in metrics}) == len(metrics)
    assert len(reference_rows) == 54 and len({key_for(r, REFERENCE_KEYS) for r in reference_rows}) == 54
    assert len(bootstrap_qualities) == 9
    assert sha(source) == protocol["source_csv_sha256"] and sha(BOOK) == protocol["original_xlsx_sha256"]
    ex.dump_json(out / "correlation_threshold_gan_complete.json", dict(completed=True, new_gans=9,
        new_ap_preparation_fits=3, generation_sets=len(qualities), prediction_rows=len(metrics),
        new_prediction_fits=27+sum(not r["fit_reused"] for r in metrics), prediction_copies=sum(r["fit_reused"] for r in metrics),
        new_GAN_prediction_fits=sum(not r["fit_reused"] for r in metrics), new_bootstrap_prediction_fits=27,
        total_new_prediction_fits=27+sum(not r["fit_reused"] for r in metrics),
        reference_noaug_reused_rows=27, reference_matched_bootstrap_rows=27, reference_noaug_bootstrap_rows=54,
        old_noaug_bootstrap_context_rows=54, bootstrap_quality_sets=9, reference_0_30_gan_rows=54, reference_0_30_quality_rows=18,
        fixed100_qualification_passes=sum(r["passed"] for r in qualities if r["checkpoint_strategy"] == "final"),
        selected_qualification_passes=sum(r["passed"] for r in qualities if r["checkpoint_strategy"] == "training_selected"),
        test_evaluations=0, original_excel_unchanged=True, source_csv_unchanged=True, elapsed_seconds=time.time()-started))
    event("experiment_complete", new_gans=9, prediction_rows=len(metrics),
        new_GAN_prediction_fits=sum(not r["fit_reused"] for r in metrics), new_bootstrap_prediction_fits=27,
        total_new_prediction_fits=27+sum(not r["fit_reused"] for r in metrics))


if __name__ == "__main__":
    main()
