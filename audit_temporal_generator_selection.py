"""Independent read-only audit of frozen training-A GAN selection.

No fitting, generator inference, downstream metrics or source-data targets are
read. Only training generator artifacts, old training calibration/checkpoints,
and the frozen protocol/selection are consumed. B is opened for descriptive
audit summaries only after all A-only decisions have been reconstructed.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

import run_experiment  # sklearn/OpenMP initialization before torch.
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "outputs" / "temporal_consistency_gan_20261014"
OLD = ROOT / "outputs" / "class_consistency_20261013"
FULL_NAMES = ["PM25", "MDA8", "NO2", "BLH", "RH", "SLP", "SSR", "T2m", "TCC",
              "U10", "V10", "U100", "V100", "U500", "V500", "U850", "V850", "TP", "WS", "DI", "RI_proxy"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def state_sha(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def array_sha(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(tuple(array.shape)).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def finite(value):
    return value is not None and np.isfinite(value)


def safe_score(value):
    return float(value) if finite(value) else float("inf")


def ratio(value, reference):
    return float(value/reference) if finite(value) and finite(reference) and reference > 0 else None


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def thresholds(protocol):
    selector = re.fullmatch(
        r"temporal candidate original gate\+A qualification; old A score<=([.\d]+) min\(parent,control\); "
        r"timeA<=([.\d]+) min\(parent,control\); noise>=([.\d]+) max\(parent,control\); "
        r"min ([.\d]+) time/parent\+([.\d]+) oldscore/parent, smaller coefficient tie", protocol["selector"])
    fallback = re.fullmatch(
        r"qualified continuation if old A score<=([.\d]+) parent, timeA<=([.\d]+)parent, "
        r"noise>=([.\d]+)parent; else preserve parent", protocol["fallback"])
    if selector is None or fallback is None:
        raise ValueError("Frozen selector/fallback wording changed: review and independently decode the protocol.")
    return dict(zip(["old_guard", "time_guard", "noise_guard", "time_score_weight", "old_score_weight"],
                    map(float, selector.groups()))) | dict(zip(
        ["fallback_old_guard", "fallback_time_guard", "fallback_noise_guard"], map(float, fallback.groups())))


def reconstruct_A(audits_A, profiles, guards):
    """The input intentionally contains no B fields or downstream data."""
    parent, control = audits_A["parent_epoch100"], audits_A["continuation_control"]
    parent_score, control_score = [safe_score(x["original_A"].get("score")) for x in (parent, control)]
    old_bound = guards["old_guard"]*min(parent_score, control_score)
    time_bound = guards["time_guard"]*min(parent["temporal_A"]["loss"], control["temporal_A"]["loss"])
    noise_bound = guards["noise_guard"]*max(parent["noise_sensitivity"], control["noise_sensitivity"])
    candidates, rows = [], []
    for name, coefficient in profiles.items():
        if coefficient == 0:
            continue
        audit = audits_A[name]
        score = audit["original_A"].get("score")
        checks = dict(final_gate=bool(audit["quality"]["passed"]), original_A=bool(audit["original_A"]["qualified"]),
                      old_score=bool(finite(score) and score <= old_bound),
                      temporal_A=bool(finite(audit["temporal_A"]["loss"]) and audit["temporal_A"]["loss"] <= time_bound),
                      noise=bool(finite(audit["noise_sensitivity"]) and audit["noise_sensitivity"] >= noise_bound))
        selection_score = None
        if all(checks.values()):
            selection_score = (guards["time_score_weight"]*audit["temporal_A"]["loss"]/max(parent["temporal_A"]["loss"], 1e-12)
                               + guards["old_score_weight"]*score/max(parent_score, 1e-12))
            candidates.append((selection_score, coefficient, name))
        rows.append(dict(profile=name, coefficient=coefficient, eligible=all(checks.values()),
                         selection_score=selection_score, old_score_bound=old_bound,
                         temporal_A_bound=time_bound, noise_bound=noise_bound, **checks))
    fallback_checks = dict(final_gate=bool(control["quality"]["passed"]),
                           original_A=bool(control["original_A"]["qualified"]),
                           old_score=bool(finite(control_score) and control_score <= guards["fallback_old_guard"]*parent_score),
                           temporal_A=bool(finite(control["temporal_A"]["loss"]) and
                               control["temporal_A"]["loss"] <= guards["fallback_time_guard"]*parent["temporal_A"]["loss"]),
                           noise=bool(finite(control["noise_sensitivity"]) and
                               control["noise_sensitivity"] >= guards["fallback_noise_guard"]*parent["noise_sensitivity"]))
    if candidates:
        selected, reason = min(candidates)[2], "temporal_A_guarded_candidate"
    elif all(fallback_checks.values()):
        selected, reason = "continuation_control", "qualified_continuation_fallback"
    else:
        selected, reason = "parent_epoch100", "preserve_parent_fallback"
    return selected, rows, dict(reason=reason, fallback_checks=fallback_checks)


def recompute_quality(frame, quotas, maximum, prep, centers):
    """Independent raw CSV domain, algebra, peak, AP and per-class quota check."""
    frame = frame.copy()
    # The saved CSV is a round-trippable decimal representation of float32 map
    # outputs. Restore that precision exactly as the original quality evaluator.
    frame[FULL_NAMES] = frame[FULL_NAMES].astype(np.float32)
    n = len(frame)
    if not n:
        return dict(passed=False, n_generated=0, quota_complete=False, quota_by_class=False,
                    assigned_class_consistent=True), {}, 0.
    raw = frame[FULL_NAMES].to_numpy(dtype=np.float64)
    y, di, ri = [frame[name].to_numpy(dtype=np.float64) for name in ["PM25", "DI", "RI_proxy"]]
    ws = np.hypot(frame.U10.to_numpy(dtype=np.float64), frame.V10.to_numpy(dtype=np.float64))
    domain = bool((frame[["PM25", "MDA8", "NO2", "BLH", "SLP", "SSR", "T2m", "TP"]].to_numpy(dtype=float) >= 0).all()
                  and frame.RH.between(0, 100).all() and frame.TCC.between(0, 1).all())
    result = dict(n_generated=n, quota_complete=n == int(np.sum(quotas)), finite=bool(np.isfinite(raw).all()),
        corr_pm_di=float(np.corrcoef(y, di)[0, 1]), corr_pm_ri_proxy=float(np.corrcoef(y, ri)[0, 1]),
        peak_exceedance_rate=float((y > maximum).mean()), generated_peak=float(y.max()),
        generated_pm_mean=float(y.mean()), generated_pm_std=float(y.std()),
        identity_WS_max_abs_error=float(np.abs(frame.WS.to_numpy(float)-ws).max()),
        identity_DI_max_abs_error=float(np.abs(di-frame.BLH.to_numpy(float)*ws).max()),
        identity_RI_max_abs_error=float(np.abs(ri-frame.NO2.to_numpy(float)-frame.MDA8.to_numpy(float)).max()),
        class_mismatch_rate=float((frame.requested_cluster != frame.assigned_cluster).mean()),
        upper_saturation_rate=float((y >= maximum*.999).mean()), domain_passed=domain)
    result["passed"] = bool(result["quota_complete"] and result["finite"] and domain and
        result["corr_pm_di"] <= 0 and result["corr_pm_ri_proxy"] >= 0 and result["peak_exceedance_rate"] == 0
        and result["class_mismatch_rate"] == 0 and result["identity_WS_max_abs_error"] <= 1e-4
        and result["identity_DI_max_abs_error"] <= .02 and result["identity_RI_max_abs_error"] <= .001
        and result["generated_pm_std"] > 1e-6)
    counts = np.bincount(frame.requested_cluster.to_numpy(int), minlength=len(quotas))
    result["quota_by_class"] = bool(np.array_equal(counts, quotas))
    selected, cluster = prep["selection"]["selected"], prep["clustering"]
    minimum, span = np.asarray(cluster["feature_minimum"]), np.asarray(cluster["feature_span"])
    environment = (frame[selected].to_numpy(float)-minimum)/span
    exemplars = (centers[selected].to_numpy(float)-minimum)/span
    environment /= np.maximum(np.linalg.norm(environment, axis=1, keepdims=True), 1e-8)
    exemplars /= np.maximum(np.linalg.norm(exemplars, axis=1, keepdims=True), 1e-8)
    similarity = np.exp(-.5*((y[:, None]-centers.PM25.to_numpy()[None, :])/cluster["sigma_y"])**2)
    assigned = (similarity*(environment @ exemplars.T)).argmax(1)
    result["assigned_class_consistent"] = bool(np.array_equal(assigned, frame.assigned_cluster.to_numpy(int)))
    return result, dict(requested_counts=counts.tolist(), quotas=list(map(int, quotas))), 0.


def probe_qualified(record):
    return bool(record.get("finite") and record.get("covered_active_classes") == record.get("n_active_classes")
                and finite(record.get("score")) and record.get("domain_passed")
                and record.get("peak_exceedance_rate") == 0
                and finite(record.get("corr_pm_di")) and record["corr_pm_di"] <= 0
                and finite(record.get("corr_pm_ri_proxy")) and record["corr_pm_ri_proxy"] >= 0)


def run(output):
    protocol_path, selection_path = output/"protocol_before_training.json", output/"generator_selection_frozen.json"
    if not selection_path.exists():
        print(json.dumps(dict(ready=False, reason="Awaiting frozen training-A selection", expected=str(selection_path))))
        return
    protocol, frozen = read(protocol_path)["protocol"], read(selection_path)
    guards, profiles = thresholds(protocol), protocol["profiles"]
    rows_A, decisions, pairs, buffer_rows, quality_rows, descriptive_rows = [], [], [], [], [], []
    errors, sources, audits_all = [], {}, {}
    sources[str(protocol_path)] = sha(protocol_path)
    sources[str(selection_path)] = sha(selection_path)
    if frozen["protocol_sha256"] != sha(protocol_path):
        errors.append("Frozen selection protocol checksum mismatch")
    expected_decisions = {(r["fold"], int(r["seed"])): r for r in frozen["decisions"]}
    for fold in protocol["folds"]:
        old = OLD/f"fold_{fold}"
        prep = read(old/"fold_preprocessing.json")
        inventory = pd.read_csv(old/"eligible_training_clusters.csv", float_precision="round_trip")
        labels, ids = inventory.cluster.to_numpy(int), inventory.endpoint_id.to_numpy(int)
        quotas = np.asarray(read(old/"quota_capped_inverse.json")["quotas"], dtype=int)
        centers = pd.read_csv(old/"cluster_centers.csv", float_precision="round_trip")
        for seed in protocol["seeds"]:
            base = output/f"fold_{fold}"/f"seed_{seed}"
            audits = {name: read(base/name/"generative_audit.json") for name in ["parent_epoch100"]+list(profiles)}
            audits_all[(fold, seed)] = audits
            # Only these four A/physical/noise fields enter the decision function.
            inputs_A = {name: {key: audit[key] for key in ["quality", "original_A", "temporal_A", "noise_sensitivity"]}
                        for name, audit in audits.items()}
            selected, candidate_rows, detail = reconstruct_A(inputs_A, profiles, guards)
            decision = expected_decisions.get((fold, int(seed)))
            exact = bool(decision is not None and selected == decision["selected"])
            decisions.append(dict(fold=fold, seed=seed, independently_selected=selected,
                                  frozen_selected=None if decision is None else decision["selected"], exact=exact, **detail))
            if not exact:
                errors.append(f"A-only selection mismatch {fold}/{seed}")
            for row in candidate_rows:
                rows_A.append(dict(fold=fold, seed=seed, **row))
            if decision is not None:
                for filename, key in [("generative_audit.json", "selected_audit_sha256"), ("synthetic.csv", "selected_synthetic_sha256")]:
                    if sha(base/selected/filename) != decision[key]:
                        errors.append(f"Frozen selected artifact changed {fold}/{seed}/{filename}")
            parent_path = old/f"seed_{seed}"/"class_and_moments"/"checkpoints"/"epoch_100.pt"
            parent = torch.load(parent_path, map_location="cpu", weights_only=True)
            sources[str(parent_path)] = sha(parent_path)
            warm = {name: read(base/name/"warm_start_inventory.json") for name in profiles}
            for name in profiles:
                sources[str(base/name/"warm_start_inventory.json")] = sha(base/name/"warm_start_inventory.json")
            pair_keys = ["parent_path", "parent_sha256", "parent_epoch", "final_epoch", "seed", "reset_seed", "additional_epochs",
                         "initial_state_sha256", "initial_cpu_rng_sha256", "initial_cuda_rng_sha256", "context_sha256",
                         "real_sha256", "endpoint_ids_sha256", "labels_sha256", "sampling_sha256", "quotas", "config"]
            pair_checks = {key: all(warm[name][key] == warm["continuation_control"][key] for name in profiles) for key in pair_keys}
            pair_checks["parent_checksum"] = all(item["parent_sha256"] == sha(parent_path) for item in warm.values())
            pair_checks["parent_config"] = all(item["config"] == parent["config"] for item in warm.values())
            pair_checks["reset_seed_expected"] = all(item["reset_seed"] == int(seed)+26011 for item in warm.values())
            expected_cpu_rng = hashlib.sha256(torch.Generator(device="cpu").manual_seed(
                int(seed)+26011).get_state().numpy().tobytes()).hexdigest()
            pair_checks["initial_cpu_rng_matches_expected_reset"] = all(
                item["initial_cpu_rng_sha256"] == expected_cpu_rng for item in warm.values())
            pair_checks["endpoint_ids_expected"] = all(item["endpoint_ids_sha256"] == array_sha(ids) for item in warm.values())
            pair_checks["labels_expected"] = all(item["labels_sha256"] == array_sha(labels) for item in warm.values())
            probability = np.asarray(parent["config"]["gan_class_probabilities"], dtype=float)
            sampling = (probability[labels]/np.bincount(labels)[labels]).astype(np.float32)
            pair_checks["sampling_expected"] = all(item["sampling_sha256"] == array_sha(sampling) for item in warm.values())
            pair_checks["quotas_expected"] = all(item["quotas"] == quotas.tolist() for item in warm.values())
            pairs.append(dict(fold=fold, seed=seed, all_paired_equal=all(pair_checks.values()), checks=pair_checks))
            if not all(pair_checks.values()):
                errors.append(f"Paired initialization/RNG/config/sampling mismatch {fold}/{seed}")
            for name in profiles:
                inventory_warm = warm[name]
                for key, state in [("generator", "generator"), ("critic", "critic"), ("mapping", "mapping"),
                                   ("class_targets", "class_objective_targets"), ("within_targets", "within_objective_targets")]:
                    if inventory_warm["initial_state_sha256"][key] != state_sha(parent[state]):
                        errors.append(f"Initial parent {key} mismatch {fold}/{seed}/{name}")
                checkpoint_path = base/name/"checkpoint.pt"
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                sources[str(checkpoint_path)] = sha(checkpoint_path)
                checks = dict(config_same_as_parent=checkpoint["config"] == parent["config"],
                    mapping_unchanged=state_sha(checkpoint["mapping"]) == state_sha(parent["mapping"]),
                    AP_targets_unchanged=state_sha(checkpoint["class_objective_targets"]) == state_sha(parent["class_objective_targets"]),
                    class_moment_targets_unchanged=state_sha(checkpoint["within_objective_targets"]) == state_sha(parent["within_objective_targets"]),
                    temporal_targets_unchanged=state_sha(checkpoint["temporal_objective_targets"]) == inventory_warm["initial_state_sha256"]["temporal_targets"],
                    G_static_buffers_unchanged=all(torch.equal(parent["generator"][key], checkpoint["generator"][key])
                        for key in ["class_means", "pm_minimum", "pm_span", "pm_upper"]),
                    D_weights_unchanged=torch.equal(parent["critic"]["weights"], checkpoint["critic"]["weights"]),
                    coefficient_exact=float(checkpoint["weight"]) == profiles[name],
                    additional_epochs_exact=int(checkpoint["epoch"]) == 100+protocol["additional_adversarial_epochs"],
                    fresh_optimizer_states_saved=all(key in checkpoint for key in ["optimizer_generator", "optimizer_critic"]))
                buffer_rows.append(dict(fold=fold, seed=seed, profile=name, all_passed=all(checks.values()), **checks))
                if not all(checks.values()):
                    errors.append(f"Final frozen buffers/config/epoch mismatch {fold}/{seed}/{name}")
                del checkpoint
            for name, audit in audits.items():
                frame = pd.read_csv(base/name/"synthetic.csv", float_precision="round_trip")
                recomputed, counts, _ = recompute_quality(frame, quotas, float(parent["config"]["pm_maximum"]), prep, centers)
                saved_quality = audit["quality"]
                common = [key for key in recomputed if key in saved_quality]
                numeric_diff = max([abs(float(recomputed[key])-float(saved_quality[key])) for key in common
                                    if isinstance(recomputed[key], float) and finite(recomputed[key]) and finite(saved_quality[key])]+[0.])
                nonnumeric_match = all(recomputed[key] == saved_quality[key] for key in common if not isinstance(recomputed[key], float))
                independent_checks = dict(saved_gate_matches=bool(recomputed["passed"] == saved_quality["passed"]),
                    saved_nonnumeric_matches=bool(nonnumeric_match), saved_numeric_matches=bool(numeric_diff <= 1e-9),
                    independent_AP_labels_match=bool(recomputed["assigned_class_consistent"]),
                    exact_quota_if_passed=bool(not recomputed["passed"] or recomputed["quota_by_class"]),
                    original_A_qualification_matches=probe_qualified(audit["original_A"]) == bool(audit["original_A"]["qualified"]))
                quality_rows.append(dict(fold=fold, seed=seed, profile=name,
                    final_qualified=bool(recomputed["passed"]), n_generated=recomputed["n_generated"],
                    requested_total=int(quotas.sum()), original_A_qualified=bool(audit["original_A"]["qualified"]),
                    original_B_qualified=bool(audit["original_B"]["qualified"]), saved_numeric_max_abs_diff=numeric_diff,
                    all_checks_passed=all(independent_checks.values()), **independent_checks, **counts))
                if not all(independent_checks.values()):
                    errors.append(f"Physical/AP/quota audit mismatch {fold}/{seed}/{name}")
                sources[str(base/name/"generative_audit.json")] = sha(base/name/"generative_audit.json")
                sources[str(base/name/"synthetic.csv")] = sha(base/name/"synthetic.csv")
            del parent
    # Only now, after nine A decisions are reconstructed, is B used descriptively.
    for (fold, seed), audits in audits_all.items():
        parent, control = audits["parent_epoch100"], audits["continuation_control"]
        for name, audit in audits.items():
            record = dict(fold=fold, seed=seed, profile=name, coefficient=profiles.get(name),
                          final_qualified=bool(audit["quality"]["passed"]),
                          original_A_qualified=bool(audit["original_A"]["qualified"]),
                          original_B_qualified=bool(audit["original_B"]["qualified"]),
                          temporal_A=audit["temporal_A"]["loss"], temporal_B=audit["temporal_B"]["loss"],
                          temporal_B_mean=audit["temporal_B"]["mean"],
                          temporal_B_delta_cov=audit["temporal_B"]["delta_cov"],
                          temporal_B_history_cov=audit["temporal_B"]["history_cov"],
                          noise_sensitivity=audit["noise_sensitivity"])
            for reference_name, reference in [("parent", parent), ("control", control)]:
                time_ratio = ratio(audit["temporal_B"]["loss"], reference["temporal_B"]["loss"])
                noise_ratio = ratio(audit["noise_sensitivity"], reference["noise_sensitivity"])
                record.update({f"B_time_ratio_to_{reference_name}": time_ratio,
                               f"noise_ratio_to_{reference_name}": noise_ratio,
                               f"B_improves_and_noise_declines_vs_{reference_name}":
                                   None if time_ratio is None or noise_ratio is None else bool(time_ratio < 1 and noise_ratio < 1)})
            descriptive_rows.append(record)
    summary = []
    table = pd.DataFrame(descriptive_rows)
    chosen_profiles = {(row["fold"], int(row["seed"])): row["independently_selected"] for row in decisions}
    selected_table = table.loc[[name == chosen_profiles[(fold, int(seed))]
                               for fold, seed, name in zip(table.fold, table.seed, table.profile)]]
    for group_names in [["profile"], ["fold", "profile"]]:
        for key, group in table.groupby(group_names, sort=False):
            key = key if isinstance(key, tuple) else (key,)
            record = dict(zip(group_names, key)) | dict(n_runs=len(group), n_final_qualified=int(group.final_qualified.sum()),
                n_original_A_qualified=int(group.original_A_qualified.sum()), n_original_B_qualified=int(group.original_B_qualified.sum()))
            for value in ["temporal_B", "noise_sensitivity", "B_time_ratio_to_parent", "B_time_ratio_to_control", "noise_ratio_to_parent", "noise_ratio_to_control"]:
                record[value+"_mean"] = group[value].mean()
                record[value+"_sd"] = group[value].std(ddof=1)
                record[value+"_n_finite"] = int(group[value].notna().sum())
            for reference in ["parent", "control"]:
                record[f"n_B_improves_and_noise_declines_vs_{reference}"] = int(group[f"B_improves_and_noise_declines_vs_{reference}"].fillna(False).sum())
            summary.append(record)
    snapshot = output/"code_snapshot"/"run_temporal_consistency_gan.py"
    code = ast.parse(snapshot.read_text(encoding="utf-8"))
    selector_function = next(node for node in code.body if isinstance(node, ast.FunctionDef) and node.name == "freeze_generator_selection")
    subscripts = [node.slice.value for node in ast.walk(selector_function) if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)]
    selection_has_no_B_or_outer = not any(key in subscripts for key in ["temporal_B", "original_B", "rmse", "pollution_rmse", "observed_pm25"])
    if not selection_has_no_B_or_outer:
        errors.append("Frozen runner selector reads B/outer subscript")
    if len(expected_decisions) != len(protocol["folds"])*len(protocol["seeds"]):
        errors.append("Frozen decisions do not cover exactly nine fold/seed cases")
    destination = output/"diagnostics"
    destination.mkdir(exist_ok=True)
    for name, rows in [("independent_A_selection_candidates.csv", rows_A),
                       ("independent_A_selection_decisions.csv", decisions),
                       ("independent_frozen_buffer_checks.csv", buffer_rows),
                       ("independent_physical_qualification_checks.csv", quality_rows),
                       ("independent_B_moments_noise_per_run.csv", descriptive_rows),
                       ("independent_selected_B_moments_noise.csv", selected_table.to_dict(orient="records")),
                       ("independent_B_moments_noise_summary.csv", summary)]:
        pd.DataFrame(rows).to_csv(destination/name, index=False, encoding="utf-8-sig")
    report = dict(verified=not errors, passed=not errors, audit_source_sha256=sha(__file__), input_sources_sha256=sources,
        no_fit=True, no_generator_inference=True, no_source_data_target_read=True,
        no_downstream_metric_read=True, no_old_test_target_read=True,
        A_decision_reconstruction_before_B_summary=True,
        frozen_runner_selection_has_no_B_or_outer_subscript=selection_has_no_B_or_outer,
        thresholds_decoded_from_frozen_protocol=guards, n_A_choices=len(decisions),
        n_A_choices_exact=sum(row["exact"] for row in decisions), n_paired_triples=len(pairs),
        paired_initializations=pairs, n_final_checkpoints=len(buffer_rows),
        n_final_checkpoints_frozen_buffers_passed=sum(row["all_passed"] for row in buffer_rows),
        n_physical_sets=len(quality_rows), n_physical_audits_exact=sum(row["all_checks_passed"] for row in quality_rows),
        qualification_counts=table.groupby("profile")["final_qualified"].agg(["sum", "count"]).to_dict(orient="index"),
        A_guard_candidate_counts=pd.DataFrame(rows_A).groupby("profile")["eligible"].agg(["sum", "count"]).to_dict(orient="index"),
        ineligible_candidate_selection_score_is_NA=all(row["selection_score"] is None for row in rows_A if not row["eligible"]),
        selected_counts=pd.Series([row["independently_selected"] for row in decisions]).value_counts().to_dict(),
        selected_workflow_B_noise_audit_only=dict(n_runs=len(selected_table),
            n_B_improves_parent=int(selected_table.B_time_ratio_to_parent.lt(1).sum()),
            n_B_improves_control=int(selected_table.B_time_ratio_to_control.lt(1).sum()),
            n_noise_declines_parent=int(selected_table.noise_ratio_to_parent.lt(1).sum()),
            n_noise_declines_control=int(selected_table.noise_ratio_to_control.lt(1).sum()),
            B_time_ratio_to_control_mean=selected_table.B_time_ratio_to_control.mean(),
            noise_ratio_to_control_mean=selected_table.noise_ratio_to_control.mean(),
            minimum_noise_ratio_to_control=selected_table.noise_ratio_to_control.min()),
        B_noise_summary=summary, errors=errors,
        interpretation=["All 36 physical-qualified and failed arms are retained; missing/nonfinite values are NA, never zero-filled.",
                        "B and noise summaries describe training-history/noise audits, not independent held-out data or predictive validation.",
                        "The 50% noise guard allows diversity loss; a smaller B moment loss may accompany reduced conditional randomness.",
                        "Summary across folds is descriptive; nine runs do not constitute nine independent data splits.",
                        "Physical covariance signs and RI_proxy remain statistical priors, not full conservation or chemical kinetics."])
    path = destination/"independent_generator_selection_audit.json"
    path.write_text(json.dumps(native(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(native({key: report[key] for key in ["passed", "n_A_choices_exact", "n_paired_triples", "n_final_checkpoints_frozen_buffers_passed", "n_physical_audits_exact", "selected_counts", "qualification_counts", "errors"]}), ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().output.resolve())
