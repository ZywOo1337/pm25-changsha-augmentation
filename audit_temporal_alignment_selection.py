"""Independent read-only audit of factorial training-A GAN selection.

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
DEFAULT_OUT = ROOT / "outputs" / "temporal_alignment_factorial_20261014"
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


FIRST = ROOT / "outputs" / "temporal_consistency_gan_20261014"
VARIANTS = ["log_prev", "raw_prev", "log_transition", "raw_transition"]
REUSED = {"parent_epoch100": "parent_epoch100", "continuation_control": "continuation_control", "log_prev": "temporal_1"}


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


def decode_guards(protocol):
    found = re.fullmatch(r"original gate\+A qualify; original score<=([.\d]+) min\(parent,control\); "
        r"commonA<=([.\d]+) min\(parent,control\); tail DI abs-group-mean-bias<=min\(parent,control\); "
        r"noise>=([.\d]+) max\(parent,control\)", protocol["A_guards"])
    ranking = re.fullmatch(r"([.\d]+) commonA/parent \+ ([.\d]+) oldA/parent; lexical fixed variant ties", protocol["ranking"])
    fallback = re.fullmatch(r"qualified control with time([\d]+)%, DI nonworse and old-score([\d]+)%/noise([\d]+)% parent guards, else parent", protocol["fallback"])
    if not all([found, ranking, fallback]):
        raise ValueError("Frozen guard/ranking wording changed; review the independent decoder.")
    old_guard, time_guard, noise_guard = map(float, found.groups())
    time_weight, old_weight = map(float, ranking.groups())
    time_percent, old_percent, noise_percent = map(float, fallback.groups())
    return dict(old_guard=old_guard, time_guard=time_guard, noise_guard=noise_guard,
        tail_DI_nonworse_factor=1., time_score_weight=time_weight, old_score_weight=old_weight,
        fallback_time_guard=1-time_percent/100, fallback_old_guard=1+old_percent/100,
        fallback_noise_guard=noise_percent/100)


def reconstruct_A(inputs, guards):
    """Only whitelisted A/physical/noise fields reach this function."""
    parent, control = inputs["parent_epoch100"], inputs["continuation_control"]
    ps, cs = safe_score(parent["original_A"].get("score")), safe_score(control["original_A"].get("score"))
    old_bound = guards["old_guard"]*min(ps, cs)
    time_bound = guards["time_guard"]*min(parent["common_A"]["loss"], control["common_A"]["loss"])
    di_bound = min(parent["tail_DI_group_mean_abs_bias_A"], control["tail_DI_group_mean_abs_bias_A"])
    noise_bound = guards["noise_guard"]*max(parent["noise_sensitivity"], control["noise_sensitivity"])
    eligible, rows = [], []
    for variant in VARIANTS:
        a = inputs[variant]
        score = a["original_A"].get("score")
        checks = dict(final_physical_gate=bool(a["quality"]["passed"]),
            original_A_qualified=bool(a["original_A"]["qualified"]),
            old_score_guard=bool(finite(score) and score <= old_bound),
            common_A_guard=bool(finite(a["common_A"]["loss"]) and a["common_A"]["loss"] <= time_bound),
            conditional_tail_DI_guard=bool(finite(a["tail_DI_group_mean_abs_bias_A"]) and a["tail_DI_group_mean_abs_bias_A"] <= di_bound),
            noise_guard=bool(finite(a["noise_sensitivity"]) and a["noise_sensitivity"] >= noise_bound))
        rank_score = None
        if all(checks.values()):
            rank_score = guards["time_score_weight"]*a["common_A"]["loss"]/max(parent["common_A"]["loss"], 1e-12)
            rank_score += guards["old_score_weight"]*score/max(ps, 1e-12)
            eligible.append((rank_score, variant))
        rows.append(dict(variant=variant, eligible=all(checks.values()), rank_score=rank_score,
            old_score_bound=old_bound, common_A_bound=time_bound, conditional_tail_DI_bound=di_bound,
            noise_bound=noise_bound, **checks))
    fallback = dict(final_gate=bool(control["quality"]["passed"]), original_A=bool(control["original_A"]["qualified"]),
        old_score=bool(finite(cs) and cs <= guards["fallback_old_guard"]*ps),
        common_A=bool(control["common_A"]["loss"] <= guards["fallback_time_guard"]*parent["common_A"]["loss"]),
        tail_DI=bool(control["tail_DI_group_mean_abs_bias_A"] <= parent["tail_DI_group_mean_abs_bias_A"]),
        noise=bool(control["noise_sensitivity"] >= guards["fallback_noise_guard"]*parent["noise_sensitivity"]))
    if eligible:
        return min(eligible)[1], rows, "eligible_factorial_variant", fallback
    if all(fallback.values()):
        return "continuation_control", rows, "qualified_control_fallback", fallback
    return "parent_epoch100", rows, "preserve_parent_fallback", fallback


def common_A_arithmetic(record, metadata):
    """Recompute raw4 A error aggregation and DI guard from saved group moments."""
    dmeans = np.asarray(metadata["group_D_means"])
    dd = np.asarray(metadata["group_D_covariances"])
    dh = np.asarray(metadata["group_D_H_covariances"])
    dimension_weights = np.asarray(metadata["delta_dimension_weights"])
    masses = np.asarray(metadata["group_masses"])
    eligible = np.asarray(metadata["eligible_groups"], dtype=bool)
    common = record["common_A"]
    groups = common["group_results"]
    assert len(groups) == 4 and metadata["variant"] == "raw_transition"
    represented, errors = np.zeros(4, bool), np.zeros((4, 3))
    maximum_group_error = 0.
    for group, g in enumerate(groups):
        represented[group] = bool(eligible[group] and g["n_rows"] >= metadata["min_batch_count"] and g["supplied_weight_mass"] > 0)
        dm = np.asarray(g["mean_delta_standardized"])
        gm = np.sum((dm-dmeans[group])**2*dimension_weights)
        gc = np.sum(((np.asarray(g["delta_covariance"])-dd[group])**2).mean(1)*dimension_weights)
        gh = np.sum(((np.asarray(g["delta_history_covariance"])-dh[group])**2).mean(1)*dimension_weights)
        errors[group] = [gm, gc, gh]
        maximum_group_error = max(maximum_group_error, abs(gm-g["mean"]), abs(gc-g["delta_cov"]), abs(gh-g["history_cov"]))
        assert g["group"] == group and g["n_rows"] == metadata["group_real_counts"][group]
        assert abs(g["frozen_quota_mass"]-masses[group]) < 1e-14
        assert bool(g["represented"]) == represented[group]
    weight = masses*represented
    if weight.sum() > 0:
        weight /= weight.sum()
    totals = weight @ errors
    loss = totals[0]+.5*totals[1]+.5*totals[2]
    max_error = max(maximum_group_error, abs(loss-common["loss"]),
        np.abs(totals-np.asarray([common[key] for key in ["mean", "delta_cov", "history_cov"]])).max())
    high_groups = [1, 3]
    di_scale = metadata["global_D_std"][1]
    di_bias = sum(masses[g]*abs(groups[g]["mean_delta_residual_standardized"][1])*di_scale for g in high_groups)/masses[high_groups].sum()
    di_error = abs(di_bias-record["tail_DI_group_mean_abs_bias_A"])
    return dict(common_A_max_abs_error=float(max_error), conditional_tail_DI_max_abs_error=float(di_error),
        recomputed_common_A_loss=float(loss), recomputed_tail_DI_group_mean_abs_bias_A=float(di_bias),
        complete_quota_census=bool(common["complete_eligible_census"] and common["n_rows"] == metadata["n_eligible"]),
        all_four_groups_represented=bool(represented.all()),
        verified=bool(max_error <= 1e-12 and di_error <= 1e-9))


def run(output):
    frozen_path, protocol_path = output/"generator_selection_frozen.json", output/"protocol_before_training.json"
    if not frozen_path.exists():
        print(json.dumps(dict(ready=False, awaiting=str(frozen_path))))
        return
    protocol, frozen = read(protocol_path)["protocol"], read(frozen_path)
    guards = decode_guards(protocol)
    assert protocol["common_selection_benchmark"].startswith("ALL profiles audited on same raw_transition")
    assert protocol["fixed_temporal_coefficient"] == 1.
    errors, sources = [], {str(protocol_path): sha(protocol_path), str(frozen_path): sha(frozen_path)}
    if frozen["protocol_sha256"] != sha(protocol_path):
        errors.append("Frozen protocol checksum mismatch")
    expected = {(r["fold"], int(r["seed"])): r for r in frozen["decisions"]}
    decisions, candidates, paired_sets, buffers, qualities, common_checks, reuse_checks = [], [], [], [], [], [], []
    for fold in protocol["folds"]:
        old = OLD/f"fold_{fold}"
        prep = read(old/"fold_preprocessing.json")
        inventory = pd.read_csv(old/"eligible_training_clusters.csv", float_precision="round_trip")
        ids, labels = inventory.endpoint_id.to_numpy(int), inventory.cluster.to_numpy(int)
        quotas = np.asarray(read(old/"quota_capped_inverse.json")["quotas"], dtype=int)
        centers = pd.read_csv(old/"cluster_centers.csv", float_precision="round_trip")
        target_metadata_path = output/f"fold_{fold}"/"targets_raw_transition.json"
        target_metadata = read(target_metadata_path)
        sources[str(target_metadata_path)] = sha(target_metadata_path)
        for seed in protocol["seeds"]:
            base = output/f"fold_{fold}"/f"seed_{seed}"
            names = ["parent_epoch100", "continuation_control"]+VARIANTS
            audits = {name: read(base/name/"generative_audit.json") for name in names}
            allowed = ["quality", "original_A", "common_A", "tail_DI_group_mean_abs_bias_A", "noise_sensitivity"]
            inputs_A = {name: {key: audit[key] for key in allowed} for name, audit in audits.items()}
            selected, rows, reason, fallback = reconstruct_A(inputs_A, guards)
            frozen_decision = expected.get((fold, int(seed)))
            exact = bool(frozen_decision is not None and selected == frozen_decision["selected"])
            decisions.append(dict(fold=fold, seed=seed, independently_selected=selected,
                frozen_selected=None if frozen_decision is None else frozen_decision["selected"], exact=exact,
                reason=reason, fallback_checks=fallback))
            candidates.extend([dict(fold=fold, seed=seed, **row) for row in rows])
            if not exact:
                errors.append(f"A-only decision mismatch {fold}/{seed}")
            if frozen_decision is not None and sha(base/selected/"generative_audit.json") != frozen_decision["audit_sha256"]:
                errors.append(f"Frozen chosen artifact changed {fold}/{seed}")
            parent_path = old/f"seed_{seed}"/"class_and_moments/checkpoints/epoch_100.pt"
            parent = torch.load(parent_path, map_location="cpu", weights_only=True)
            sources[str(parent_path)] = sha(parent_path)
            warm_paths = {"continuation_control": FIRST/f"fold_{fold}"/f"seed_{seed}"/"continuation_control/warm_start_inventory.json",
                          "log_prev": FIRST/f"fold_{fold}"/f"seed_{seed}"/"temporal_1/warm_start_inventory.json"}
            warm_paths.update({name: base/name/"warm_start_inventory.json" for name in protocol["new_variants"]})
            warm = {name: read(path) for name, path in warm_paths.items()}
            sources.update({str(path): sha(path) for path in warm_paths.values()})
            pair_keys = ["parent_path", "parent_sha256", "parent_epoch", "final_epoch", "seed", "reset_seed", "additional_epochs",
                "initial_cpu_rng_sha256", "initial_cuda_rng_sha256", "context_sha256", "real_sha256", "endpoint_ids_sha256",
                "labels_sha256", "sampling_sha256", "quotas", "config"]
            pair = {key: all(item[key] == warm["continuation_control"][key] for item in warm.values()) for key in pair_keys}
            shared = ["generator", "critic", "mapping", "class_targets", "within_targets"]
            pair["shared_initial_states"] = all(all(item["initial_state_sha256"][key] == warm["continuation_control"]["initial_state_sha256"][key]
                for key in shared) for item in warm.values())
            expected_cpu_rng = hashlib.sha256(torch.Generator(device="cpu").manual_seed(int(seed)+26011).get_state().numpy().tobytes()).hexdigest()
            pair["CPU_rng_expected"] = all(item["initial_cpu_rng_sha256"] == expected_cpu_rng for item in warm.values())
            pair["reset_seed_expected"] = all(item["reset_seed"] == int(seed)+26011 for item in warm.values())
            pair["parent_checksum"] = all(item["parent_sha256"] == sha(parent_path) for item in warm.values())
            pair["config_parent_exact"] = all(item["config"] == parent["config"] for item in warm.values())
            pair["eligible_labels_ids_exact"] = all(item["endpoint_ids_sha256"] == array_sha(ids) and item["labels_sha256"] == array_sha(labels) for item in warm.values())
            probability = np.asarray(parent["config"]["gan_class_probabilities"], dtype=float)
            sampling = (probability[labels]/np.bincount(labels)[labels]).astype(np.float32)
            pair["sampling_expected"] = all(item["sampling_sha256"] == array_sha(sampling) for item in warm.values())
            pair["quotas_expected"] = all(item["quotas"] == quotas.tolist() for item in warm.values())
            for item in warm.values():
                for key, state in [("generator", "generator"), ("critic", "critic"), ("mapping", "mapping"),
                                   ("class_targets", "class_objective_targets"), ("within_targets", "within_objective_targets")]:
                    if item["initial_state_sha256"][key] != state_sha(parent[state]):
                        errors.append(f"Initial parent {key} mismatch {fold}/{seed}")
            paired_sets.append(dict(fold=fold, seed=seed, n_warmstart_profiles=5, verified=all(pair.values()), checks=pair,
                temporal_target_hashes_intentionally_differ={name: item["initial_state_sha256"]["temporal_targets"] for name, item in warm.items()}))
            if not all(pair.values()):
                errors.append(f"Paired shared state/RNG/config/sampling mismatch {fold}/{seed}")
            for variant in protocol["new_variants"]:
                checkpoint_path = base/variant/"checkpoint.pt"
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                sources[str(checkpoint_path)] = sha(checkpoint_path)
                checks = dict(config_unchanged=checkpoint["config"] == parent["config"],
                    mapping_unchanged=state_sha(checkpoint["mapping"]) == state_sha(parent["mapping"]),
                    AP_targets_unchanged=state_sha(checkpoint["class_objective_targets"]) == state_sha(parent["class_objective_targets"]),
                    class_moment_targets_unchanged=state_sha(checkpoint["within_objective_targets"]) == state_sha(parent["within_objective_targets"]),
                    temporal_targets_frozen=state_sha(checkpoint["temporal_objective_targets"]) == warm[variant]["initial_state_sha256"]["temporal_targets"],
                    G_buffers_unchanged=all(torch.equal(parent["generator"][key], checkpoint["generator"][key]) for key in ["class_means", "pm_minimum", "pm_span", "pm_upper"]),
                    D_weights_unchanged=torch.equal(parent["critic"]["weights"], checkpoint["critic"]["weights"]),
                    weight_epoch_exact=checkpoint["weight"] == 1. and checkpoint["epoch"] == 120,
                    variant_exact=checkpoint.get("variant") == variant,
                    optimizers_saved=all(key in checkpoint for key in ["optimizer_generator", "optimizer_critic"]))
                buffers.append(dict(fold=fold, seed=seed, variant=variant, verified=all(checks.values()), **checks))
                if not all(checks.values()):
                    errors.append(f"Final frozen buffer/config/coefficient mismatch {fold}/{seed}/{variant}")
                del checkpoint
            for name, audit in audits.items():
                calculation = common_A_arithmetic(audit, target_metadata)
                common_checks.append(dict(fold=fold, seed=seed, profile=name, **calculation))
                if not calculation["verified"] or not calculation["complete_quota_census"] or not calculation["all_four_groups_represented"]:
                    errors.append(f"Common A/tail DI arithmetic or census mismatch {fold}/{seed}/{name}")
                frame_path = base/name/"synthetic.csv"
                frame = pd.read_csv(frame_path, float_precision="round_trip")
                q, counts, _ = recompute_quality(frame, quotas, parent["config"]["pm_maximum"], prep, centers)
                saved = audit["quality"]
                common_keys = [key for key in q if key in saved]
                difference = max([abs(float(q[key])-float(saved[key])) for key in common_keys if isinstance(q[key], float)
                    and finite(q[key]) and finite(saved[key])]+[0.])
                matched = all(q[key] == saved[key] for key in common_keys if not isinstance(q[key], float))
                checks = dict(saved_gate_exact=q["passed"] == saved["passed"], saved_scalar_values_exact=difference <= 1e-9,
                    saved_other_values_exact=matched, AP_assignment_exact=q["assigned_class_consistent"],
                    per_class_quota_exact_if_passed=not q["passed"] or q["quota_by_class"],
                    original_A_qualification_exact=probe_qualified(audit["original_A"]) == bool(audit["original_A"]["qualified"]))
                qualities.append(dict(fold=fold, seed=seed, profile=name, qualified=bool(q["passed"]), n_generated=q["n_generated"],
                    original_A_qualified=bool(audit["original_A"]["qualified"]), original_A_score=audit["original_A"]["score"],
                    common_A_loss=audit["common_A"]["loss"], tail_DI_group_mean_abs_bias_A=audit["tail_DI_group_mean_abs_bias_A"],
                    original_gate_reason="passed" if q["passed"] else "failed: preserved without replacing/filling score",
                    saved_scalar_max_abs_diff=difference, verified=all(checks.values()), **checks, **counts))
                if not all(checks.values()):
                    errors.append(f"Physical/AP/quota audit mismatch {fold}/{seed}/{name}")
                sources[str(base/name/"generative_audit.json")] = sha(base/name/"generative_audit.json")
                sources[str(frame_path)] = sha(frame_path)
                if name in REUSED:
                    old_folder = FIRST/f"fold_{fold}"/f"seed_{seed}"/REUSED[name]
                    previous_audit = read(old_folder/"generative_audit.json")
                    expected_path = parent_path if name == "parent_epoch100" else old_folder/"checkpoint.pt"
                    original = pd.read_csv(old_folder/"synthetic.csv", float_precision="round_trip")
                    original[FULL_NAMES], frame[FULL_NAMES] = original[FULL_NAMES].astype(np.float32), frame[FULL_NAMES].astype(np.float32)
                    copied = dict(checkpoint_path_exact=Path(audit["checkpoint"]).resolve() == expected_path.resolve(),
                        checkpoint_hash_exact=audit["checkpoint_sha256"] == sha(expected_path),
                        original_A_exact=audit["original_A"] == previous_audit["original_A"],
                        noise_probe_matches=abs(audit["noise_sensitivity"]-previous_audit["noise_sensitivity"]) < 1e-10,
                        synthetic_values_exact=original.equals(frame),
                        synthetic_bytes_exact=sha(frame_path) == sha(old_folder/"synthetic.csv"),
                        quota_completion_values_exact=pd.read_csv(base/name/"quota_completion.csv").equals(pd.read_csv(old_folder/"quota_completion.csv")),
                        original_physical_quality_exact=saved == previous_audit["quality"])
                    reuse_checks.append(dict(fold=fold, seed=seed, profile=name, verified=all(copied.values()), **copied))
                    if not all(copied.values()):
                        errors.append(f"Reused baseline checkpoint/CSV/probe mismatch {fold}/{seed}/{name}")
            del parent
    first_hashes = read(FIRST/"runtime_code_sha256_train.json")
    old_code = {name: dict(expected=value, current=sha(ROOT/name), identical=value == sha(ROOT/name)) for name, value in first_hashes.items()}
    if not all(item["identical"] for item in old_code.values()):
        errors.append("First-round old code changed")
    current_hashes = read(output/"runtime_code_sha256_train.json")
    corrected_snapshot = output/"code_snapshot_train"
    if not corrected_snapshot.exists():
        corrected_snapshot = output/"code_snapshot"
    snapshot_checks = {name: dict(expected=value, live=sha(ROOT/name), snapshot=sha(corrected_snapshot/name),
        live_matches=value == sha(ROOT/name), corrected_snapshot_matches=value == sha(corrected_snapshot/name)) for name, value in current_hashes.items()}
    if not all(item["live_matches"] and item["corrected_snapshot_matches"] for item in snapshot_checks.values()):
        errors.append("Actual training runtime/corrected snapshot checksum mismatch")
    source = ast.parse((corrected_snapshot/"run_temporal_alignment_factorial.py").read_text(encoding="utf-8"))
    select_function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "select")
    accesses = [node.slice.value for node in ast.walk(select_function) if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant)]
    selector_A_only_common = not any(key in accesses for key in ["common_B", "own_A", "own_B", "original_B", "rmse", "pollution_rmse", "observed_pm25"])
    if not selector_A_only_common:
        errors.append("Selector accesses B/own-objective/outer data")
    if len(expected) != len(protocol["folds"])*len(protocol["seeds"]):
        errors.append("Frozen decisions not exactly nine")
    destination = output/"diagnostics"
    destination.mkdir(exist_ok=True)
    for filename, data in [("independent_A_candidates.csv", candidates), ("independent_A_decisions.csv", decisions),
                           ("independent_checkpoint_buffer_checks.csv", buffers), ("independent_physical_qualification_checks.csv", qualities),
                           ("independent_common_A_tail_DI_arithmetic.csv", common_checks), ("independent_reused_baseline_checks.csv", reuse_checks)]:
        pd.DataFrame(data).to_csv(destination/filename, index=False, encoding="utf-8-sig")
    quality_table = pd.DataFrame(qualities)
    report = dict(verified=not errors, errors=errors, audit_code_sha256=sha(__file__), input_sources_sha256=sources,
        no_fit=True, no_generator_inference=True, no_source_data_target_read=True, no_downstream_metric_read=True, no_old_test_target_read=True,
        no_B_fields_used_for_selection_or_static_checks=True, selector_only_A_common_raw_transition=selector_A_only_common,
        thresholds_decoded_from_protocol=guards, n_A_choices=len(decisions), n_A_choices_exact=sum(row["exact"] for row in decisions),
        decisions=decisions, selected_counts=pd.Series([row["independently_selected"] for row in decisions]).value_counts().to_dict(),
        n_shared_initial_state_paired_sets=len(paired_sets), paired_sets=paired_sets,
        n_new_checkpoints_frozen_buffers_verified=sum(row["verified"] for row in buffers),
        n_physical_sets=len(qualities), n_physical_set_audits_verified=sum(row["verified"] for row in qualities),
        qualification_counts=quality_table.groupby("profile")["qualified"].agg(["sum", "count"]).to_dict(orient="index"),
        failed_physical_sets=quality_table.loc[~quality_table.qualified].to_dict(orient="records"),
        n_common_A_arithmetic_verified=sum(row["verified"] for row in common_checks),
        maximum_common_A_arithmetic_error=max(row["common_A_max_abs_error"] for row in common_checks),
        maximum_conditional_tail_DI_arithmetic_error=max(row["conditional_tail_DI_max_abs_error"] for row in common_checks),
        n_reused_baseline_checks_verified=sum(row["verified"] for row in reuse_checks),
        A_candidate_eligibility_counts=pd.DataFrame(candidates).groupby("variant")["eligible"].agg(["sum", "count"]).to_dict(orient="index"),
        ineligible_candidate_rank_score_is_NA=all(row["rank_score"] is None for row in candidates if not row["eligible"]),
        old_first_round_code_unchanged=old_code, actual_training_snapshot_checks=snapshot_checks,
        actual_training_snapshot=str(corrected_snapshot), initial_draft_and_pre_fit_repair_preserved=(output/"implementation_repair_before_training.json").exists(),
        tail_DI_metric_formula="sum_{g in {1,3}} M_g * abs(mean_standardized_delta_DI_g - frozen_real_target_g) * global_raw_delta_DI_std / sum_{g in {1,3}} M_g",
        interpretation=["All candidates use one raw_transition A benchmark; own objectives are excluded from ranking.",
            "The DI guard is absolute bias of conditional group means in m^2/s, not per-row MAE or absolute pooled bias.",
            "Groups 1 and 3 use real TRAINING endpoint PM>75; this is neither fake-current filtering nor inference-time oracle routing.",
            "Failed physical sets and ineligible candidates remain in CSV/JSON with NA rank scores, never zero-filled.",
            "Saved moment arithmetic is independently checked; another audit performs actual generator inference recomputation."])
    path = destination/"independent_generator_selection_audit.json"
    path.write_text(json.dumps(native(report), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(native({key: report[key] for key in ["verified", "n_A_choices_exact", "selected_counts", "n_new_checkpoints_frozen_buffers_verified",
        "n_physical_sets", "n_physical_set_audits_verified", "qualification_counts", "n_common_A_arithmetic_verified", "n_reused_baseline_checks_verified", "errors"]}), ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    run(parser.parse_args().output.resolve())


