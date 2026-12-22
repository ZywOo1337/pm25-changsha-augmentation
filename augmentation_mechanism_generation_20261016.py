"""Shared-bank generation for a fixed-predictor augmentation mechanism study.

No fitting occurs here.  Each pair reuses the same frozen epoch-100 conditional
GAN trained without DI/RI covariance losses.  Basic legality and AP matching
are common to both arms; only G_S rejects complete banks by the old global
covariance-sign checks.  These checks are population proxy priors, not a
per-observation chemical law.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import time

import run_experiment as ex  # sklearn precedes torch in this environment.
import full_environment_gan as joint
import gan_checkpoint_control as control
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "outputs" / "capped_recon2_physics_20261013"
MAX_BANKS = 20
BANK_SEED_STRIDE = 1_000_003
FOLDS = {
    "main": ("2022-02-28", "2023-08-31"),
    "historical_2020": ("2020-02-29", "2021-02-28"),
    "historical_2021": ("2021-02-28", "2022-02-28"),
}
FRAME_META = ["context_id", "requested_cluster", "assigned_cluster"]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _track(callback, path):
    """A supplied callback receives one existing source Path, synchronously."""
    path = Path(path)
    if callback is not None:
        callback(path)
    return path


def _checkpoint_path(fold_name, seed):
    return (SOURCE_ROOT / f"fold_{fold_name}" / f"seed_{seed}" /
            "capped_inverse" / "recon_2" / "physics_0" /
            "checkpoints" / "epoch_100.pt")


def _saved_generation_path(fold_name, seed):
    return _checkpoint_path(fold_name, seed).parent.parent / "final" / "synthetic.csv"


def prepare_fold(fold_name, train_engineered_prefix, output_folder,
                 track_callback=None, device=None):
    """Restore a fold using frozen training artifacts; never select or fit AP.

    The supplied dataframe must contain exactly this fold's training prefix,
    already engineered by run_experiment.engineer.  It may not include even one
    validation row.  The returned namespace has the interface required by the
    original fixed-set generator and checkpoint loader.
    """
    if fold_name not in FOLDS:
        raise ValueError(f"Unknown fold: {fold_name}")
    source = SOURCE_ROOT / f"fold_{fold_name}"
    prep_path = _track(track_callback, source / "fold_preprocessing.json")
    quota_path = _track(track_callback, source / "quota_capped_inverse.json")
    labels_path = _track(track_callback, source / "eligible_training_clusters.csv")
    centers_path = _track(track_callback, source / "cluster_centers.csv")
    checkpoint_path = _track(track_callback, _checkpoint_path(fold_name, 42))
    data_path = _track(track_callback, ROOT / "data" / "supplied_data.csv")
    source_paths = [prep_path, quota_path, labels_path, centers_path,
                    checkpoint_path, data_path]
    prep = _read_json(prep_path)
    quota_record = _read_json(quota_path)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    _assert_zero_covariance_checkpoint(saved)
    train = train_engineered_prefix.copy().reset_index(drop=True)
    if "date" not in train:
        raise ValueError("The training prefix requires engineered date values.")
    dates = pd.to_datetime(train.date)
    end = pd.Timestamp(FOLDS[fold_name][0])
    if (len(train) != prep["n_train"] or not dates.is_monotonic_increasing or
            dates.max() != end or dates.min() != pd.Timestamp(prep["train_start"]) or
            dates.gt(end).any() or not dates.diff().iloc[1:].eq(pd.Timedelta(days=1)).all()):
        raise ValueError("Pass exactly the contiguous frozen training prefix; no validation rows.")
    if not set(joint.FULL_NAMES).issubset(train.columns):
        raise ValueError("The training prefix lacks full engineered environmental columns.")
    raw = train[joint.FULL_NAMES].to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite training values.")
    minimum = np.asarray(prep["full_minimum"], dtype=np.float64)
    span = np.asarray(prep["full_span"], dtype=np.float64)
    np.testing.assert_array_equal(raw.min(axis=0), minimum)
    np.testing.assert_array_equal(np.maximum(raw.max(axis=0)-minimum, 1e-8), span)
    normalized = ((raw-minimum)/span).astype(np.float32)
    context, primitive_real, ids = ex.construct_windows(
        normalized[:, :len(joint.PRIMITIVES)], cfg["window"])
    assignments = pd.read_csv(labels_path)
    np.testing.assert_array_equal(ids, assignments.endpoint_id.to_numpy(dtype=int))
    np.testing.assert_array_equal(
        dates.iloc[ids].to_numpy(), pd.to_datetime(assignments.date).to_numpy())
    labels = assignments.cluster.to_numpy(dtype=int)
    counts = np.asarray(prep["clustering"]["counts"], dtype=int)
    quotas = np.asarray(quota_record["quotas"], dtype=int)
    if (len(quotas) != len(counts) or len(counts) != cfg["n_classes"] or
            int(quotas.sum()) != quota_record["total"] or len(ids) != prep["n_eligible"] or
            labels.min() < 0 or labels.max() >= len(counts)):
        raise ValueError("Frozen class labels, quotas and generator disagree.")
    if (np.bincount(labels, minlength=len(counts)) == 0).any():
        raise ValueError("A frozen class has no eligible training history.")
    np.testing.assert_array_equal(np.asarray(cfg["gan_class_probabilities"]), quotas/quotas.sum())
    centers = pd.read_csv(centers_path, float_precision="round_trip")
    selected = list(prep["selection"]["selected"])
    np.testing.assert_array_equal(
        centers[joint.FULL_NAMES].to_numpy(dtype=np.float64),
        raw[np.asarray(prep["clustering"]["center_indices"], dtype=int)])
    device = torch.device("cpu" if device is None else device)
    mapping = joint.FullEnvironmentalMap(minimum, span, float(train.PM25.max())).to(device)
    for key, value in mapping.state_dict().items():
        torch.testing.assert_close(value.cpu(), saved["mapping"][key].cpu(), rtol=0, atol=0)
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    receipt = dict(
        fold=fold_name, train_start=str(dates.min().date()), train_end=str(dates.max().date()),
        n_train=len(train), n_eligible=len(ids), n_classes=len(counts),
        quotas=quotas.tolist(), total=int(quotas.sum()), window=int(cfg["window"]),
        restored_frozen_AP=True, new_AP_fits=0, new_generator_fits=0,
        validation_rows_read_by_module=0, frozen_mapping_exact=True,
        source_preprocessing_sha256=_sha(prep_path), source_checkpoint_sha256=_sha(checkpoint_path),
        source_hashes={str(path): _sha(path) for path in source_paths},
        device=str(device),
    )
    ex.dump_json(folder / "generation_fold_restoration.json", receipt)
    return SimpleNamespace(
        name=fold_name, folder=folder, device=device, train=train,
        train_end=FOLDS[fold_name][0], minimum=minimum, span=span,
        context=context, primitive_real=primitive_real, ids=ids,
        real=normalized[ids], labels=labels, counts=counts, quotas=quotas,
        selected=selected, centers=centers, cluster=prep["clustering"],
        mapping=mapping, cfg=cfg, restoration=receipt,
        source_hashes=receipt["source_hashes"],
    )


def _assert_zero_covariance_checkpoint(saved):
    cfg = saved["config"]
    if (saved.get("epoch") != 100 or cfg["physics_weight"] != 0 or
            cfg["reconstruction_weight"] != 2 or cfg["moment_weight"] != 5 or
            cfg["pretrain_epochs"]+cfg["epochs"] != 100 or
            cfg.get("class_consistency_weight", 0) != 0 or
            cfg.get("within_class_weight", 0) != 0 or
            saved["primitive_names"] != joint.PRIMITIVES):
        raise ValueError("This study only reuses the frozen physics_0/recon2 epoch100 route.")


def basic_qualified(quality):
    """Legality common to both arms; excludes the two tested covariance signs."""
    return bool(
        quality.get("quota_complete") and quality.get("finite") and
        quality.get("domain_passed") and quality.get("peak_exceedance_rate") == 0 and
        quality.get("class_mismatch_rate") == 0 and
        quality.get("identity_WS_max_abs_error", np.inf) <= 1e-4 and
        quality.get("identity_DI_max_abs_error", np.inf) <= .02 and
        quality.get("identity_RI_max_abs_error", np.inf) <= .001 and
        quality.get("generated_pm_std", 0) > 1e-6)


def _write_frame_npz(path, frame):
    np.savez_compressed(
        path, full_names=np.asarray(joint.FULL_NAMES),
        full_values=frame[joint.FULL_NAMES].to_numpy(dtype=np.float32),
        context_id=frame.context_id.to_numpy(dtype=np.int64),
        requested_cluster=frame.requested_cluster.to_numpy(dtype=np.int64),
        assigned_cluster=frame.assigned_cluster.to_numpy(dtype=np.int64))


def _bank0_reproduction(frame, source_path):
    previous = pd.read_csv(source_path, float_precision="round_trip")
    if list(previous.columns) != list(frame.columns):
        raise ValueError("Bank0 columns differ from the frozen final synthetic set.")
    # CSV displays the shortest float32 decimals; recover the actual generator
    # values before demanding bitwise equality rather than compare CSV float64s.
    np.testing.assert_array_equal(
        frame[joint.FULL_NAMES].to_numpy(dtype=np.float32),
        previous[joint.FULL_NAMES].to_numpy(dtype=np.float32))
    np.testing.assert_array_equal(
        frame[FRAME_META].to_numpy(dtype=np.int64),
        previous[FRAME_META].to_numpy(dtype=np.int64))
    return dict(source=str(source_path), source_sha256=_sha(source_path),
                n_rows=len(frame), recovered_float32_exact=True, metadata_exact=True)


def _generate_bank_with_raw(g, fold, cfg, seed):
    """Original generate_fixed_set, adding receipts without RNG consumption.

    Keep this loop and random call order identical to the original.  The
    separately checked bank0 proves accepted values and quota attempts are
    exactly reproduced.  Raw candidates include those rejected by common AP
    matching, so bank qualification and its limited search are auditable.
    """
    rng = np.random.default_rng(seed+811)
    torch.manual_seed(seed+811)
    frames, records, raw_records = [], [], []
    candidate_offset = 0
    for cluster, quota in enumerate(fold.quotas):
        if quota == 0:
            continue
        choices = np.flatnonzero(fold.labels == cluster)
        if not len(choices):
            records.append(dict(cluster=cluster, requested=int(quota), accepted=0,
                                attempted=0, nonfinite_candidates=0,
                                reason="no continuous training history"))
            continue
        accepted, attempted, nonfinite = 0, 0, 0
        for round_index in range(cfg["generation_max_rounds"]):
            if accepted >= quota:
                break
            size = min(1024, max(128, (quota-accepted)*3))
            chosen = rng.choice(choices, size=size, replace=True)
            c = torch.as_tensor(fold.context[chosen], dtype=torch.float32,
                                device=fold.device)
            with torch.no_grad():
                _, raw = fold.mapping(g(
                    c, torch.randn(size, cfg["noise_dim"], device=fold.device),
                    torch.full((size,), cluster, dtype=torch.long, device=fold.device)))
            frame = pd.DataFrame(raw.cpu().numpy(), columns=joint.FULL_NAMES)
            finite = np.isfinite(frame.to_numpy()).all(axis=1)
            nonfinite += int((~finite).sum())
            inferred = np.full(size, -1, dtype=int)
            if finite.any():
                inferred[finite] = ex.classify_generated(
                    frame.loc[finite], fold.selected, fold.centers, fold.cluster)
            mask = (inferred == cluster) & finite
            mask &= frame.PM25.to_numpy(dtype=np.float64) <= cfg["pm_maximum"]
            good = np.flatnonzero(mask)[:quota-accepted]
            selected_mask = np.zeros(size, dtype=bool)
            selected_mask[good] = True
            raw_records.append(dict(
                full_values=frame[joint.FULL_NAMES].to_numpy(dtype=np.float32),
                candidate_id=np.arange(candidate_offset, candidate_offset+size, dtype=np.int64),
                context_id=fold.ids[chosen].astype(np.int64),
                requested_cluster=np.full(size, cluster, dtype=np.int64),
                assigned_cluster=inferred.astype(np.int64),
                round_index=np.full(size, round_index, dtype=np.int64),
                finite=finite, common_acceptance_mask=mask, selected_for_bank=selected_mask))
            candidate_offset += size
            frame = frame.iloc[good].copy()
            frame["context_id"] = fold.ids[chosen[good]]
            frame["requested_cluster"] = cluster
            frame["assigned_cluster"] = inferred[good]
            frames.append(frame)
            accepted += len(frame)
            attempted += size
        records.append(dict(cluster=cluster, requested=int(quota), accepted=int(accepted),
                            attempted=attempted, nonfinite_candidates=nonfinite))
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=joint.FULL_NAMES+FRAME_META)
    raw_arrays = {key: np.concatenate([record[key] for record in raw_records], axis=0)
                  for key in raw_records[0]} if raw_records else {}
    return result, pd.DataFrame(records), raw_arrays


def generate_pair(fold_name, seed, fold, output_folder, track_callback=None,
                  max_banks=MAX_BANKS):
    """Return G and G_S from the same ordered stream of at most 20 full banks.

    Return schema: G / G_S (DataFrame or None), G_bank / G_S_bank (int or None),
    bank_quality (list of dict), bank_completion (list of dict), banks_attempted,
    source_checkpoint, bank0_reproduction, and elapsed_seconds.  All attempted
    banks are saved.  No failed arm is replaced by a different seed or budget.
    """
    if fold_name != fold.name or seed not in [42, 2026, 3407]:
        raise ValueError("Use one of the frozen fold/seed pairs.")
    if max_banks != MAX_BANKS:
        raise ValueError("The predeclared maximum is exactly 20 candidate banks.")
    folder = Path(output_folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "generation_pair_complete.json").exists():
        raise FileExistsError("A completed generation pair exists; consume its saved banks.")
    checkpoint = _track(track_callback, _checkpoint_path(fold_name, seed))
    previous = _track(track_callback, _saved_generation_path(fold_name, seed))
    previous_completion = _track(track_callback, previous.with_name("quota_completion.csv"))
    source_hashes = dict(fold.source_hashes)
    for path in [checkpoint, previous, previous_completion]:
        source_hashes[str(path)] = _sha(path)
    saved = torch.load(checkpoint, map_location=fold.device, weights_only=True)
    _assert_zero_covariance_checkpoint(saved)
    for key, value in fold.mapping.state_dict().items():
        torch.testing.assert_close(value.cpu(), saved["mapping"][key].cpu(), rtol=0, atol=0)
    g, cfg = control.load_checkpoint(checkpoint, fold)
    if cfg != saved["config"] or cfg["n_classes"] != len(fold.quotas):
        raise ValueError("Loaded checkpoint differs from the frozen fold.")
    np.testing.assert_array_equal(np.asarray(cfg["gan_class_probabilities"]), fold.quotas/fold.quotas.sum())
    g.eval()
    frames = {"G": None, "G_S": None}
    selected = {"G_bank": None, "G_S_bank": None}
    quality_rows, completion_rows = [], []
    started = time.perf_counter()
    reproduction = None
    for bank in range(max_banks):
        generation_seed = int(seed+BANK_SEED_STRIDE*bank)
        bank_started = time.perf_counter()
        frame, completion, raw_arrays = _generate_bank_with_raw(g, fold, cfg, generation_seed)
        quality = joint.accepted_physics(frame, fold.train, int(fold.quotas.sum()))
        # The original function's accepted count plus matching AP labels implies
        # the quotas, but verify the actual output distribution independently.
        actual_counts = np.bincount(frame.requested_cluster.to_numpy(dtype=int),
                                    minlength=len(fold.quotas)) if len(frame) else np.zeros_like(fold.quotas)
        quota_exact = bool(np.array_equal(actual_counts, fold.quotas))
        if quality["quota_complete"] and not quota_exact:
            raise RuntimeError("A supposedly complete bank violates the frozen class quotas.")
        base_ok = basic_qualified(quality) and quota_exact
        bank_folder = folder / f"bank_{bank:02d}"
        bank_folder.mkdir(parents=True, exist_ok=True)
        frame.to_csv(bank_folder / "synthetic.csv", index=False)
        _write_frame_npz(bank_folder / "synthetic_float32.npz", frame)
        np.savez_compressed(bank_folder / "raw_candidates_float32.npz",
                            full_names=np.asarray(joint.FULL_NAMES), **raw_arrays)
        completion.to_csv(bank_folder / "quota_completion.csv", index=False)
        if bank == 0:
            reproduction = _bank0_reproduction(frame, previous)
            old_completion = pd.read_csv(previous_completion)
            pd.testing.assert_frame_equal(completion, old_completion, check_dtype=False)
            reproduction["quota_attempts_exact"] = True
            reproduction["csv_bytes_exact"] = _sha(bank_folder/"synthetic.csv") == _sha(previous)
            ex.dump_json(folder / "bank0_reproduction.json", reproduction)
        row = dict(bank=bank, generation_seed=generation_seed,
                   actual_torch_numpy_seed=generation_seed+811,
                   basic_qualified=base_ok, quota_distribution_exact=quota_exact,
                   attempted_candidates=int(completion.attempted.sum()),
                   elapsed_seconds=float(time.perf_counter()-bank_started), **quality)
        quality_rows.append(row)
        for record in completion.to_dict("records"):
            completion_rows.append(dict(bank=bank, generation_seed=generation_seed, **record))
        ex.dump_json(bank_folder / "quality.json", row)
        pd.DataFrame(quality_rows).to_csv(folder / "bank_quality.csv", index=False)
        pd.DataFrame(completion_rows).to_csv(folder / "bank_completion.csv", index=False)
        if selected["G_bank"] is None and base_ok:
            frames["G"], selected["G_bank"] = frame.copy(), bank
        if selected["G_S_bank"] is None and base_ok and quality["passed"]:
            frames["G_S"], selected["G_S_bank"] = frame.copy(), bank
        print(json.dumps(dict(event="mechanism_bank", fold=fold_name, seed=seed,
                              bank=bank, basic=base_ok, process_passed=quality["passed"],
                              selected_G=selected["G_bank"], selected_G_S=selected["G_S_bank"],
                              corr_pm_di=quality.get("corr_pm_di"),
                              corr_pm_ri_proxy=quality.get("corr_pm_ri_proxy")), ensure_ascii=False), flush=True)
        if selected["G_bank"] is not None and selected["G_S_bank"] is not None:
            break
    receipt = dict(
        completed=True, fold=fold_name, seed=seed, max_banks=max_banks,
        banks_attempted=len(quality_rows), **selected,
        G_available=frames["G"] is not None, G_S_available=frames["G_S"] is not None,
        arms_identical=selected["G_bank"] is not None and selected["G_bank"] == selected["G_S_bank"],
        source_checkpoint=str(checkpoint), source_checkpoint_sha256=_sha(checkpoint),
        source_hashes=source_hashes,
        bank_seed_rule=f"seed + {BANK_SEED_STRIDE} * bank; original generator then adds 811",
        bank0_reproduction=reproduction,
        selection_scope="Generation legality and prescribed global DI/RI signs only; no prediction outcomes",
        candidate_storage_scope="All attempted raw float32 candidates and exact accepted float32 bank rows; common masks/context/AP metadata in NPZ",
        new_generator_fits=0, validation_rows_read_by_module=0,
        elapsed_seconds=float(time.perf_counter()-started),
        failure_reason=None if frames["G_S"] is not None else
            "No complete process-qualified bank found within the fixed candidate budget; not a proof of infeasibility",
    )
    ex.dump_json(folder / "generation_pair_complete.json", receipt)
    del g
    return dict(**frames, **selected, bank_quality=quality_rows,
                bank_completion=completion_rows, banks_attempted=len(quality_rows),
                bank_count=len(quality_rows), n_requested=int(fold.quotas.sum()),
                inventory=quality_rows, source_hashes=source_hashes,
                bank0_exact=bool(reproduction["recovered_float32_exact"]),
                source_checkpoint=str(checkpoint), bank0_reproduction=reproduction,
                elapsed_seconds=receipt["elapsed_seconds"], receipt=receipt)


def restore_frozen_fold(train, fold_name, device, track=None):
    """Minimal runner interface; does not write to the frozen source folder.

    Use prepare_fold directly when the runner has a designated restoration
    output directory.  This wrapper uses a new diagnostics receipt directory.
    """
    output = ROOT / "diagnostics" / "augmentation_mechanism_20261016" / f"fold_{fold_name}"
    return prepare_fold(fold_name, train, output, track_callback=track, device=device)


def generate_shared_banks(fold, seed, out, max_banks=MAX_BANKS, track=None):
    """Minimal runner interface; see generate_pair for the full return schema."""
    return generate_pair(fold.name, seed, fold, out,
                         track_callback=track, max_banks=max_banks)
