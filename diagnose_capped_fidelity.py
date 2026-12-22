"""Training-only fidelity of final capped/inverse GAN sets and exact bootstrap.

The diagnostic never fits a GAN or a predictor and never scores a validation
label. Its comparisons are descriptive: low empirical class variance does not
prove mode collapse, and nearest-training distance does not establish fidelity
to an unseen distribution. Class composition is held at each arm's quota.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIMITIVES = ["PM25", "MDA8", "NO2", "BLH", "RH", "SLP", "SSR", "T2m", "TCC",
              "U10", "V10", "U100", "V100", "U500", "V500", "U850", "V850", "TP"]
FULL_NAMES = PRIMITIVES + ["WS", "DI", "RI_proxy"]
SEEDS = [42, 2026, 3407]
FOLDS = ["main", "historical_2020", "historical_2021"]


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, value):
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_train_only(path, train_end):
    """Only convert labels/environment from rows at or before train_end."""
    last = int(train_end.replace("-", ""))
    rows = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            date = int(row["Date"])
            if date <= last:
                rows.append(dict(Date=date, **{c: float(row[c]) for c in PRIMITIVES}))
    frame = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    frame["RH"] = frame.RH.clip(0., 100.)
    frame["WS"] = np.hypot(frame.U10, frame.V10)
    frame["DI"] = frame.BLH * frame.WS
    frame["RI_proxy"] = frame.NO2 + frame.MDA8
    return frame


def weighted_quantile(values, weights, probability):
    order = np.argsort(values, kind="stable")
    values, weights = np.asarray(values)[order], np.asarray(weights)[order]
    cumulative = np.cumsum(weights) / weights.sum()
    return float(values[min(int(np.searchsorted(cumulative, probability, side="left")), len(values)-1)])


def nearest_rms(query, reference, scale, leave_self_out=False):
    """RMS of global-training z differences; derived fields are excluded."""
    if len(query) == 0 or len(reference) == 0:
        return np.array([], dtype=float)
    distance = np.sqrt(np.mean(np.square((query[:, None, :] - reference[None, :, :]) / scale), axis=2))
    if leave_self_out:
        if len(query) != len(reference):
            raise ValueError("Self exclusion requires the same indexed real set.")
        if len(reference) < 2:
            return np.full(len(query), np.nan)
        np.fill_diagonal(distance, np.inf)
    return distance.min(axis=1)


def support_audit(frame, train, scale, metadata):
    """Observed statistical support; this is separate from physical domains."""
    values = frame[PRIMITIVES].to_numpy(float)
    reference = train[PRIMITIVES].to_numpy(float)
    lower, upper, mean = reference.min(axis=0), reference.max(axis=0), reference.mean(axis=0)
    if not len(values):
        summary = dict(support_outside_any_primitive_fraction=None,
            support_outside_any_primitive_fraction_over_1e_6_std=None,
            support_max_absolute_train_z=None, support_max_excess_train_std=None)
        details = []
        for index, primitive in enumerate(PRIMITIVES):
            details.append(dict(**metadata, primitive=primitive, n_generated=0,
                training_minimum=float(lower[index]), training_maximum=float(upper[index]),
                training_mean=float(mean[index]), training_population_std=float(scale[index]),
                outside_training_minmax_fraction=None, outside_over_1e_6_std_fraction=None,
                below_training_minimum_fraction=None, above_training_maximum_fraction=None,
                maximum_support_excess_train_std=None, maximum_absolute_train_z=None))
        return summary, details
    below, above = values < lower, values > upper
    excess = np.maximum(np.maximum(lower-values, values-upper), 0.) / scale
    absolute_z = np.abs((values-mean) / scale)
    summary = dict(support_outside_any_primitive_fraction=float((below|above).any(axis=1).mean()),
        support_outside_any_primitive_fraction_over_1e_6_std=float((excess>1e-6).any(axis=1).mean()),
        support_max_absolute_train_z=float(absolute_z.max()), support_max_excess_train_std=float(excess.max()))
    details = []
    for index, primitive in enumerate(PRIMITIVES):
        details.append(dict(**metadata, primitive=primitive, n_generated=len(values),
            training_minimum=float(lower[index]), training_maximum=float(upper[index]),
            training_mean=float(mean[index]), training_population_std=float(scale[index]),
            outside_training_minmax_fraction=float((below[:, index]|above[:, index]).mean()),
            outside_over_1e_6_std_fraction=float((excess[:, index]>1e-6).mean()),
            below_training_minimum_fraction=float(below[:, index].mean()),
            above_training_maximum_fraction=float(above[:, index].mean()),
            maximum_support_excess_train_std=float(excess[:, index].max()),
            maximum_absolute_train_z=float(absolute_z[:, index].max())))
    return summary, details


def diagnose(frame, real, labels, quotas, scale, metadata):
    required = set(PRIMITIVES) | {"requested_cluster"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Incomplete generated columns: {required-set(frame.columns)}")
    if not np.isfinite(frame[PRIMITIVES].to_numpy(float)).all():
        raise ValueError("Nonfinite generated values; retain failure upstream rather than silently omit rows.")
    active = np.flatnonzero(quotas > 0)
    raw_real = real[PRIMITIVES].to_numpy(float)
    raw_synthetic = frame[PRIMITIVES].to_numpy(float)
    generated_labels = frame.requested_cluster.to_numpy(int)
    if not np.isin(generated_labels, active).all():
        raise ValueError("Generated rows have inactive or out-of-range requested classes.")
    total = int(quotas.sum())
    per_class, nearest_values, nearest_weights = [], [], []
    leave_out_values, leave_out_weights = [], []
    weighted_real_variance = weighted_synthetic_variance = finite_quota_expected_bootstrap_variance = 0.
    weighted_signed_shift = weighted_absolute_shift = 0.
    clone_fraction = near_fraction = 0.
    represented_quota = singleton_quota = 0
    for cluster in active:
        real_points = raw_real[labels == cluster]
        generated = raw_synthetic[generated_labels == cluster]
        if not len(real_points):
            raise ValueError("Active class has no eligible training endpoints.")
        quota, count = int(quotas[cluster]), len(generated)
        weight = quota / total
        real_pm_mean = float(real_points[:, 0].mean())
        real_pm_std = float(real_points[:, 0].std(ddof=0))
        weighted_real_variance += weight * real_pm_std**2
        finite_quota_expected_bootstrap_variance += weight * (1.-1./quota) * real_pm_std**2
        leave_out = nearest_rms(real_points, real_points, scale, leave_self_out=True)
        if np.isfinite(leave_out).all():
            leave_out_values.extend(leave_out.tolist())
            leave_out_weights.extend([weight / len(leave_out)] * len(leave_out))
        class_row = dict(**metadata, cluster=int(cluster), quota=quota,
            eligible_real_count=len(real_points), synthetic_count=count, quota_fulfilled=count == quota,
            empirical_pm_std_ddof=0, real_pm_mean=real_pm_mean, real_pm_std=real_pm_std,
            finite_quota_expected_bootstrap_pm_std_rms=float(real_pm_std*np.sqrt(1.-1./quota)),
            synthetic_pm_mean=None, synthetic_pm_std=None, synthetic_to_real_pm_std=None,
            pm_mean_shift=None, pm_mean_shift_global_train_z=None,
            nn_rms_median=None, nn_rms_p90=None, exact_clone_fraction=None,
            near_real_fraction_rms_le_1e_6=None, real_leave_self_out_nn_rms_median=
                float(np.median(leave_out)) if np.isfinite(leave_out).all() else None)
        if count:
            represented_quota += quota
            singleton_quota += quota if count == 1 else 0
            pm_mean = float(generated[:, 0].mean())
            pm_std = float(generated[:, 0].std(ddof=0))
            shift = pm_mean - real_pm_mean
            distance = nearest_rms(generated, real_points, scale)
            exact = (generated[:, None, :] == real_points[None, :, :]).all(axis=2).any(axis=1)
            near = distance <= 1e-6
            weighted_synthetic_variance += weight * pm_std**2
            weighted_signed_shift += weight * shift
            weighted_absolute_shift += weight * abs(shift)
            clone_fraction += weight * float(exact.mean())
            near_fraction += weight * float(near.mean())
            nearest_values.extend(distance.tolist())
            nearest_weights.extend([weight / count] * count)
            class_row.update(synthetic_pm_mean=pm_mean, synthetic_pm_std=pm_std,
                synthetic_to_real_pm_std=pm_std/real_pm_std if len(real_points)>=2 and real_pm_std>1e-12 else None,
                pm_mean_shift=shift, pm_mean_shift_global_train_z=shift/scale[0],
                nn_rms_median=float(np.median(distance)), nn_rms_p90=float(np.quantile(distance, .9)),
                exact_clone_fraction=float(exact.mean()), near_real_fraction_rms_le_1e_6=float(near.mean()))
        per_class.append(class_row)
    all_represented = represented_quota == total
    actual_counts = np.bincount(generated_labels, minlength=len(quotas))
    quota_complete = np.array_equal(actual_counts, quotas)
    real_within_std = float(np.sqrt(weighted_real_variance))
    finite_quota_bootstrap_std = float(np.sqrt(finite_quota_expected_bootstrap_variance))
    synthetic_within_std = float(np.sqrt(weighted_synthetic_variance)) if all_represented else None
    summary = dict(**metadata, n_generated=len(frame), expected_quota_total=total,
        quota_complete=quota_complete, active_classes=len(active), represented_classes=sum(r["synthetic_count"]>0 for r in per_class),
        represented_quota_fraction=represented_quota/total, singleton_class_quota_fraction=singleton_quota/total,
        quota_weighted_real_within_pm_std=real_within_std,
        finite_quota_expected_bootstrap_within_pm_std_rms=finite_quota_bootstrap_std,
        quota_weighted_synthetic_within_pm_std=synthetic_within_std,
        within_pm_std_ratio=synthetic_within_std/real_within_std if synthetic_within_std is not None and real_within_std>1e-12 else None,
        within_pm_std_ratio_to_finite_quota_expected_bootstrap_rms=synthetic_within_std/finite_quota_bootstrap_std
            if synthetic_within_std is not None and finite_quota_bootstrap_std>1e-12 else None,
        quota_weighted_pm_mean_shift=weighted_signed_shift if all_represented else None,
        quota_weighted_absolute_class_pm_mean_shift=weighted_absolute_shift if all_represented else None,
        quota_weighted_exact_clone_fraction=clone_fraction if all_represented else None,
        quota_weighted_near_real_fraction_rms_le_1e_6=near_fraction if all_represented else None,
        quota_weighted_nn_rms_median=weighted_quantile(nearest_values, nearest_weights, .5) if nearest_values else None,
        quota_weighted_nn_rms_p90=weighted_quantile(nearest_values, nearest_weights, .9) if nearest_values else None,
        real_leave_self_out_quota_weighted_nn_rms_median=weighted_quantile(leave_out_values, leave_out_weights, .5) if leave_out_values else None,
        distance_quantiles_reweighted_over="represented classes only; inspect represented_quota_fraction",
        actual_to_requested_quota_l1_fraction=float(np.abs(actual_counts-quotas).sum()/total))
    return summary, per_class


def self_check():
    # A known mean-matched point distribution has zero within variation but a
    # positive nearest-real distance; exact bootstrap has zero clone distance.
    reference = np.tile(np.array([[0.], [2.]]), (1, len(PRIMITIVES)))
    real = pd.DataFrame(reference, columns=PRIMITIVES)
    at_mean = pd.DataFrame(np.ones_like(reference), columns=PRIMITIVES)
    at_mean["requested_cluster"] = 0
    summary, _ = diagnose(at_mean, real, np.array([0, 0]), np.array([2]), np.ones(len(PRIMITIVES)), {})
    assert summary["quota_weighted_real_within_pm_std"] == 1.
    assert summary["quota_weighted_synthetic_within_pm_std"] == 0.
    assert np.isclose(summary["finite_quota_expected_bootstrap_within_pm_std_rms"], np.sqrt(.5))
    assert summary["quota_weighted_nn_rms_median"] == 1.
    assert summary["quota_weighted_pm_mean_shift"] == 0.
    assert summary["quota_weighted_exact_clone_fraction"] == 0.
    bootstrap = real.copy(); bootstrap["requested_cluster"] = 0
    summary, _ = diagnose(bootstrap, real, np.array([0, 0]), np.array([2]), np.ones(len(PRIMITIVES)), {})
    assert summary["within_pm_std_ratio"] == 1.
    assert summary["quota_weighted_exact_clone_fraction"] == 1.
    assert summary["quota_weighted_nn_rms_p90"] == 0.
    assert summary["real_leave_self_out_quota_weighted_nn_rms_median"] == 2.
    missing = bootstrap.iloc[:0]
    summary, _ = diagnose(missing, real, np.array([0, 0]), np.array([2]), np.ones(len(PRIMITIVES)), {})
    assert not summary["quota_complete"] and summary["within_pm_std_ratio"] is None
    singleton = bootstrap.iloc[:1]
    summary, _ = diagnose(singleton, real, np.array([0, 0]), np.array([2]), np.ones(len(PRIMITIVES)), {})
    assert not summary["quota_complete"] and summary["singleton_class_quota_fraction"] == 1.
    outside = pd.DataFrame(np.full_like(reference, 3.), columns=PRIMITIVES)
    summary, _ = support_audit(outside, real, np.ones(len(PRIMITIVES)), {})
    assert summary["support_outside_any_primitive_fraction"] == 1.
    assert summary["support_max_excess_train_std"] == 1.
    assert summary["support_max_absolute_train_z"] == 2.


def raw_probe_for_incomplete(quality, out):
    """A fixed third bank, before class rejection, for all failed final quotas."""
    # Established sklearn/scipy import precedes torch on this Windows runtime.
    import run_experiment as ex
    import full_environment_gan as joint
    import gan_checkpoint_control as control
    import torch

    assert joint.PRIMITIVES == PRIMITIVES
    torch.set_num_threads(4)
    baseline_rng_state = torch.get_rng_state().clone()
    failed = quality[(quality.checkpoint_strategy=="final")&(~quality.quota_complete)].copy()
    summary_rows, class_rows, support_rows, inventories = [], [], [], []
    for row in failed.to_dict("records"):
        name, seed, coefficient = row["fold"], int(row["seed"]), float(row["physics_weight"])
        folder = out/f"fold_{name}"
        model_folder = folder/f"seed_{seed}"/"capped_inverse"/"recon_2"/f"physics_{coefficient:g}"
        prep = read_json(folder/"fold_preprocessing.json")
        train = load_train_only(ROOT/"data"/"supplied_data.csv", prep["train_end"])
        inventory = pd.read_csv(folder/"eligible_training_clusters.csv")
        ids, labels = inventory.endpoint_id.to_numpy(int), inventory.cluster.to_numpy(int)
        quotas = np.array(read_json(folder/"quota_capped_inverse.json")["quotas"], dtype=int)
        active = np.flatnonzero(quotas > 0)
        dense_epoch = read_json(model_folder/"selection_choices.json")["epochs"]["dense_selected"]
        epochs = [("final", 100)] + ([] if dense_epoch is None else [("dense_selected", int(dense_epoch))])
        private_seed = seed + 27301
        rng = np.random.default_rng(private_seed)
        chosen = np.concatenate([rng.choice(np.flatnonzero(labels==c), size=128, replace=True) for c in active])
        requested = np.repeat(active, 128)
        endpoint_ids = ids[chosen]
        real = train.iloc[ids].reset_index(drop=True)
        scale = np.maximum(train[PRIMITIVES].to_numpy(float).std(axis=0, ddof=0), 1e-8)
        centers = pd.read_csv(folder/"cluster_centers.csv", float_precision="round_trip")
        mapping = joint.FullEnvironmentalMap(prep["full_minimum"], prep["full_span"], prep["maximum"])
        normalized = ((train[FULL_NAMES].to_numpy(float)-np.array(prep["full_minimum"]))/np.array(prep["full_span"])).astype(np.float32)
        context, noise = None, None
        shared_inventory = dict(fold=name, seed=seed, physics_weight=coefficient, bank="C_fixed_raw_probe",
            private_seed=private_seed, draws_per_active_class=128, endpoint_ids=endpoint_ids.tolist(),
            requested_classes=requested.tolist(), active_classes=active.tolist(), dense_selected_epoch=dense_epoch,
            checkpoint_comparison=epochs, pre_class_rejection=True, cpu_only=True,
            maximum_endpoint_date=int(train.Date.iloc[endpoint_ids].max()), train_end=prep["train_end"])
        for strategy, epoch in epochs:
            checkpoint = model_folder/"checkpoints"/f"epoch_{epoch:03d}.pt"
            checkpoint_sha = sha(checkpoint)
            # Model constructors initialize tensors. Fork saves/restores the
            # process CPU RNG so even loading a checkpoint has no RNG effect.
            with torch.random.fork_rng(devices=[]):
                g, cfg = control.load_checkpoint(checkpoint, SimpleNamespace(device=torch.device("cpu")))
            if context is None:
                context = torch.tensor(np.stack([normalized[t-cfg["window"]:t, :len(PRIMITIVES)] for t in endpoint_ids]))
                generator = torch.Generator(device="cpu").manual_seed(private_seed)
                noise = torch.randn(len(chosen), cfg["noise_dim"], generator=generator)
                shared_inventory["window"] = cfg["window"]
                shared_inventory["noise_dim"] = cfg["noise_dim"]
                shared_inventory["noise_sha256"] = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
            modes = [(module, module.training) for module in g.modules()]
            g.eval()
            try:
                chunks = []
                with torch.no_grad():
                    for start in range(0, len(chosen), 512):
                        stop = min(start+512, len(chosen))
                        regime = torch.tensor(requested[start:stop], dtype=torch.long)
                        _, raw = mapping(g(context[start:stop], noise[start:stop], regime))
                        chunks.append(raw.numpy())
                frame = pd.DataFrame(np.concatenate(chunks), columns=FULL_NAMES)
            finally:
                for module, mode in modes:
                    module.training = mode
            assert sha(checkpoint) == checkpoint_sha
            finite = np.isfinite(frame.to_numpy(float)).all(axis=1)
            assigned = np.full(len(frame), -1, dtype=int)
            assigned[finite] = ex.classify_generated(frame.loc[finite], prep["selection"]["selected"], centers, prep["clustering"])
            matching = finite & (assigned == requested)
            per_class_matching = np.array([matching[requested==c].mean() for c in active])
            metadata = dict(fold=name, seed=seed, physics_weight=coefficient, checkpoint_strategy=strategy,
                checkpoint_epoch=epoch, checkpoint_sha256=checkpoint_sha, bank="C_fixed_raw_probe",
                pre_class_rejection=True, draws_per_active_class=128)
            support, fields = support_audit(frame.loc[finite], train, scale, metadata)
            support_rows.extend(dict(**f, requested_cluster="all") for f in fields)
            summary_rows.append(dict(**metadata, raw_probe_rows=len(frame), finite_fraction=float(finite.mean()),
                matching_fraction_class_balanced=float(matching.mean()),
                matching_fraction_quota_weighted=float((quotas[active]/quotas.sum())@per_class_matching),
                minimum_class_matching_fraction=float(per_class_matching.min()),
                active_classes=len(active), covered_active_classes=int((per_class_matching>0).sum()),
                whole_active_class_coverage=bool((per_class_matching>0).all()),
                assigned_class_histogram=json.dumps({int(c):int(n) for c,n in zip(*np.unique(assigned, return_counts=True))}),
                statistics_on_finite_raw_rows_only=True, **support))
            for c in active:
                mask = requested == c
                observed = real.PM25.to_numpy(float)[labels==c]
                subset = frame.loc[mask & finite]
                generated_pm = subset.PM25.to_numpy(float)
                real_mean, real_std = float(observed.mean()), float(observed.std(ddof=0))
                pm_mean, pm_std = (float(generated_pm.mean()), float(generated_pm.std(ddof=0))) if len(generated_pm) else (None, None)
                class_support, fields = support_audit(subset, train, scale, metadata)
                support_rows.extend(dict(**f, requested_cluster=int(c)) for f in fields)
                class_rows.append(dict(**metadata, requested_cluster=int(c), requested_quota=int(quotas[c]),
                    raw_draws=int(mask.sum()), finite_raw_draws=len(subset), matching_fraction=float(matching[mask].mean()),
                    assigned_class_histogram=json.dumps({int(k):int(n) for k,n in zip(*np.unique(assigned[mask], return_counts=True))}),
                    eligible_real_class_count=len(observed), real_class_pm_mean=real_mean, real_class_pm_std=real_std,
                    raw_pm_mean=pm_mean, raw_pm_std=pm_std,
                    raw_pm_mean_shift=None if pm_mean is None else pm_mean-real_mean,
                    raw_pm_mean_shift_global_train_z=None if pm_mean is None else (pm_mean-real_mean)/scale[0],
                    raw_pm_std_to_real_class_std=pm_std/real_std if pm_std is not None and real_std>1e-12 else None,
                    **class_support))
            del g
        inventories.append(shared_inventory)
    assert torch.equal(baseline_rng_state, torch.get_rng_state())
    return summary_rows, class_rows, support_rows, inventories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"outputs"/"capped_recon2_physics_20261013")
    parser.add_argument("--inverse-reference", type=Path, default=ROOT/"outputs"/"gan_checkpoint_reconstruction_20261013")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        print("Known-distribution, clone, leave-self-out and failure diagnostics passed.", flush=True)
        return
    out, previous = args.output.resolve(), args.inverse_reference.resolve()
    if not (out/"capped_recon2_physics_complete.json").exists():
        raise RuntimeError("Complete the frozen capped GAN experiment before fidelity analysis.")
    destination = out/"train_only_fidelity"
    destination.mkdir(exist_ok=True)
    protocol = dict(primary_checkpoint="final epoch100", gan_arms=["capped_covariance", "capped_no_covariance", "inverse_covariance"],
        secondary="For every quota-incomplete capped final set, also diagnose its dense-selected set; retain unavailable choices",
        raw_probe="Every quota-incomplete final GAN: compare epoch100 and existing dense choice before class rejection; bankC128 draws per active class; private seed+27301; CPU torch4 threads",
        raw_probe_rng="Exact same history/noise tensors within checkpoint pair; local numpy/Torch generators; loading within torch fork_rng; assert process CPU RNG unchanged",
        bootstrap="same exact capped quota; seed+811; sample eligible endpoints within class with replacement",
        folds=FOLDS, seeds=SEEDS, distance_features=PRIMITIVES,
        distance_scale="population std of primitive variables over complete real training fold; floor1e-8",
        distance="same-class nearest training-point RMS z distance (Euclidean/sqrt18)",
        exact_clone="bit-exact equality across all18 raw primitive values, not approximate distance",
        support_audit="Primitive min/max of all real training rows; report strict outside fraction and fraction with excess>1e-6 training std",
        support_maximum_z="max over generated points and primitive fields of |(value-training_mean)/training_std|",
        variation="sqrt(sum(q_i/sum(q) * population_variance(PM25 within class_i)))",
        finite_quota_bootstrap_expected_variance="sum(q_i/sum(q) * (1-1/q_i) * real_class_population_variance); RMS from expectation, not expected std",
        incomplete_sets="Retained; missing active classes make whole-quota variation and mean/clone aggregates unavailable",
        quantiles="inverse weighted empirical CDF; represented classes are reweighted q_i/n_generated_i",
        source_csv_sha256=sha(ROOT/"data"/"supplied_data.csv"), script_sha256=sha(Path(__file__)),
        no_fitting=True, no_checkpoint_selection=True, no_validation_or_test_label_analysis=True,
        limitations=["Training-nearest distance is descriptive and does not test unseen-distribution fidelity",
            "Low within-class variation alone does not prove mode collapse; quota1 has unavoidable observed variance0",
            "Primitive features can still be correlated; derived WS/DI/RI are excluded to avoid exact algebraic duplicate dimensions",
            "Same-class real leave-self-out reference is a scale aid, not a held-out baseline",
            "Changing quota policy changes the population composition; retain each arm's actual requested quotas",
            "Training min/max is statistical support, not a physical bound; support extrapolation is not automatically physical invalidity",
            "Only class-accepted generated rows are available; this cannot diagnose the discarded/raw candidate pool",
            "Rare-class population std estimates are descriptive; inspect real/generated sample counts"])
    frozen = destination/"diagnostic_protocol_before_analysis.json"
    if frozen.exists():
        if read_json(frozen) != protocol:
            raise RuntimeError("Frozen diagnostic definitions changed; use a new destination.")
    else:
        write_json(frozen, protocol)
    quality = pd.read_csv(out/"accepted_quality.csv")
    old_quality = pd.read_csv(previous/"accepted_quality.csv")
    summaries, classes, inputs, support_rows, secondary_unavailable = [], [], [], [], []
    for name in FOLDS:
        folder, old_folder = out/f"fold_{name}", previous/f"fold_{name}"
        prep, old_prep = read_json(folder/"fold_preprocessing.json"), read_json(old_folder/"fold_preprocessing.json")
        for key in ["train_end", "n_train", "n_eligible", "full_minimum", "full_span", "clustering", "primitives"]:
            assert prep[key] == old_prep[key], (name, key)
        assert prep["primitives"] == PRIMITIVES
        inventory = pd.read_csv(folder/"eligible_training_clusters.csv")
        old_inventory = pd.read_csv(old_folder/"eligible_training_clusters.csv")
        pd.testing.assert_frame_equal(inventory, old_inventory)
        ids, labels = inventory.endpoint_id.to_numpy(int), inventory.cluster.to_numpy(int)
        train = load_train_only(ROOT/"data"/"supplied_data.csv", prep["train_end"])
        assert len(train) == prep["n_train"] and len(ids) == prep["n_eligible"]
        assert int(train.Date.max()) <= int(prep["train_end"].replace("-", ""))
        real = train.iloc[ids].reset_index(drop=True)
        scale = np.maximum(train[PRIMITIVES].to_numpy(float).std(axis=0, ddof=0), 1e-8)
        capped = np.array(read_json(folder/"quota_capped_inverse.json")["quotas"], dtype=int)
        inverse = np.array(read_json(old_folder/"quota_patent_inverse.json")["quotas"], dtype=int)
        inputs.append(dict(fold=name, train_end=prep["train_end"], real_training_rows=len(train), eligible_endpoints=len(ids),
            primitive_population_std=scale.tolist(), preprocessing_sha256=sha(folder/"fold_preprocessing.json"),
            eligible_inventory_sha256=sha(folder/"eligible_training_clusters.csv")))
        for seed in SEEDS:
            sources = []
            for coefficient in [0., .2]:
                path = folder/f"seed_{seed}"/"capped_inverse"/"recon_2"/f"physics_{coefficient:g}"/"final"/"synthetic.csv"
                q = quality[(quality.fold==name)&(quality.seed==seed)&(quality.physics_weight==coefficient)&(quality.checkpoint_strategy=="final")]
                assert len(q) == 1
                arm = "capped_no_covariance" if coefficient==0 else "capped_covariance"
                sources.append((arm, "capped_inverse", coefficient, capped, path, q.iloc[0]))
                if not bool(q.iloc[0].quota_complete):
                    secondary = quality[(quality.fold==name)&(quality.seed==seed)&(quality.physics_weight==coefficient)&
                        (quality.checkpoint_strategy=="dense_selected")]
                    assert len(secondary) == 1
                    dense_path = path.parent.parent/"dense_selected"/"synthetic.csv"
                    if bool(secondary.iloc[0].selected_checkpoint_available):
                        sources.append((arm+"_dense_after_incomplete_final", "capped_inverse", coefficient, capped, dense_path, secondary.iloc[0]))
                    else:
                        secondary_unavailable.append(dict(fold=name, seed=seed, physics_weight=coefficient,
                            checkpoint_strategy="dense_selected", reason="No training-A-qualified dense checkpoint"))
            path = old_folder/f"seed_{seed}"/"patent_inverse"/"recon_2"/"final"/"synthetic.csv"
            q = old_quality[(old_quality.fold==name)&(old_quality.seed==seed)&(old_quality.policy=="patent_inverse")&
                (old_quality.reconstruction_weight==2.)&(old_quality.checkpoint_strategy=="final")]
            assert len(q) == 1
            sources.append(("inverse_covariance", "patent_inverse", .2, inverse, path, q.iloc[0]))
            for arm, policy, coefficient, quotas, path, row in sources:
                frame = pd.read_csv(path, float_precision="round_trip")
                # Generator output was float32. Restore it before comparisons,
                # as csv decimal strings are only its shortest representations.
                frame[PRIMITIVES] = frame[PRIMITIVES].astype(np.float32)
                assert len(frame) == int(row.n_generated)
                metadata = dict(fold=name, seed=seed, arm=arm, policy=policy, physics_weight=coefficient,
                    reconstruction_weight=2., checkpoint_strategy=row.checkpoint_strategy, checkpoint_epoch=int(row.checkpoint_epoch),
                    upstream_physics_passed=bool(row.passed), upstream_quota_complete=bool(row.quota_complete),
                    source_path=str(path), source_sha256=sha(path))
                summary, per_class = diagnose(frame, real, labels, quotas, scale, metadata)
                support_summary, support_detail = support_audit(frame, train, scale, metadata)
                summary.update(support_summary); support_rows.extend(support_detail)
                assert summary["quota_complete"] == metadata["upstream_quota_complete"]
                summaries.append(summary); classes.extend(per_class)
            rng = np.random.default_rng(seed+811)
            chosen = np.concatenate([rng.choice(np.flatnonzero(labels==c), size=q, replace=True) for c, q in enumerate(capped) if q])
            bootstrap = real.iloc[chosen].copy().reset_index(drop=True)
            bootstrap["requested_cluster"] = labels[chosen]
            metadata = dict(fold=name, seed=seed, arm="capped_real_bootstrap", policy="capped_inverse", physics_weight=None,
                reconstruction_weight=None, checkpoint_strategy="not_applicable", checkpoint_epoch=None,
                upstream_physics_passed=None, upstream_quota_complete=True,
                source_path="Exact reconstruction from eligible real endpoints; seed+811", source_sha256=None)
            summary, per_class = diagnose(bootstrap, real, labels, capped, scale, metadata)
            support_summary, support_detail = support_audit(bootstrap, train, scale, metadata)
            summary.update(support_summary); support_rows.extend(support_detail)
            assert summary["quota_complete"] and np.isclose(summary["quota_weighted_exact_clone_fraction"], 1.)
            assert summary["quota_weighted_nn_rms_p90"] == 0.
            summaries.append(summary); classes.extend(per_class)
    table, detail = pd.DataFrame(summaries), pd.DataFrame(classes)
    table.to_csv(destination/"fidelity_summary.csv", index=False)
    detail.to_csv(destination/"fidelity_by_class.csv", index=False)
    pd.DataFrame(support_rows).to_csv(destination/"primitive_training_support_audit.csv", index=False)
    numeric = ["quota_weighted_real_within_pm_std", "quota_weighted_synthetic_within_pm_std", "within_pm_std_ratio",
        "finite_quota_expected_bootstrap_within_pm_std_rms", "within_pm_std_ratio_to_finite_quota_expected_bootstrap_rms",
        "quota_weighted_absolute_class_pm_mean_shift", "quota_weighted_nn_rms_median", "quota_weighted_nn_rms_p90",
        "quota_weighted_exact_clone_fraction", "singleton_class_quota_fraction", "represented_quota_fraction",
        "support_outside_any_primitive_fraction", "support_outside_any_primitive_fraction_over_1e_6_std",
        "support_max_absolute_train_z", "support_max_excess_train_std"]
    grouped = table.groupby(["fold", "arm"], sort=False)[numeric].agg(["mean", "count"])
    grouped.columns = ["_".join(c) for c in grouped.columns]
    grouped.reset_index().to_csv(destination/"fidelity_three_seed_descriptive_summary.csv", index=False)
    write_json(destination/"training_input_audit.json", inputs)
    write_json(destination/"unavailable_secondary_diagnostics.json", secondary_unavailable)
    assert int((table.checkpoint_strategy!="dense_selected").sum()) == 36
    raw_summaries, raw_classes, raw_support, raw_inventories = raw_probe_for_incomplete(quality, out)
    pd.DataFrame(raw_summaries).to_csv(destination/"raw_failed_final_probe_summary.csv", index=False)
    pd.DataFrame(raw_classes).to_csv(destination/"raw_failed_final_probe_by_class.csv", index=False)
    pd.DataFrame(raw_support).to_csv(destination/"raw_failed_final_primitive_support.csv", index=False)
    write_json(destination/"raw_failed_final_probe_inventory.json", raw_inventories)
    write_json(destination/"fidelity_complete.json", dict(completed=True, arms=len(table), class_rows=len(detail),
        new_gan_trainings=0, new_predictor_fits=0, validation_or_test_labels_scored=0,
        incomplete_quota_arms=int((~table.quota_complete).sum()), known_distribution_checks_passed=True,
        expected_primary_arms=36, secondary_dense_arms=int((table.checkpoint_strategy=="dense_selected").sum()),
        raw_failed_final_checkpoint_probes=len(raw_summaries), raw_failed_final_cases=len(raw_inventories),
        raw_probe_cpu_rng_unchanged=True, raw_probe_original_checkpoints_unchanged=True,
        unavailable_secondary_arms=len(secondary_unavailable), incomplete_arms_preserved=True,
        support_is_statistical_not_physical=True, discarded_candidate_pool_not_diagnosed=True))
    print(f"Train-only fidelity saved: {len(table)} arms, {len(detail)} class records, {int((~table.quota_complete).sum())} incomplete sets.", flush=True)
    print(grouped[["within_pm_std_ratio_mean", "quota_weighted_nn_rms_median_mean"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
