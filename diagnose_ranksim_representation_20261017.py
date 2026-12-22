"""Read-only hidden-neighbor diagnostics for 36 completed inner checkpoints.

Run only after all nine RankSim inner trajectories and epoch choices are
frozen.  This is an analysis of already fitted models, with no optimizer,
parameter update, GAN, generated data, or new source-CSV numeric access.
The cross-set rank discrepancy is a diagnostic, not the identical batchwise
training loss or a new predictor. Inner validation was used to select epochs,
so these measurements are not independent generalization evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import sklearn  # Initialize this environment's compatible OpenMP runtime.
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
NEW = ROOT/"outputs/ranksim_temporal_20261017"
OLD = ROOT/"outputs/positive_temporal_20261017"
OUT = ROOT/"diagnostics/ranksim_representation_20261017"
FOLDS = {"main": "2022-02-28", "historical_2020": "2020-02-29", "historical_2021": "2021-02-28"}
SEEDS = (42, 2026, 3407)
METHODS = ("MSE", "MSE_RankSim")
POLICIES = ("selected", "fixed200")
K = 20
EPS = 1e-12
METRIC_NAMES = (
    "neighbor_target_abs_distance", "neighbor_high_fraction",
    "neighbor_target_mean_minus_true", "neighbor_mean_target_abs_bias",
    "neighbor_phase_mismatch_fraction", "cross_set_rank_MSE",
    "neighbor_mean_cosine", "neighbor_zero_norm_fraction",
)
INPUTS = {}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def track(path):
    path = Path(path).resolve()
    digest = sha(path)
    if str(path) in INPUTS and INPUTS[str(path)] != digest:
        raise AssertionError(f"Input changed while diagnosing: {path}")
    INPUTS[str(path)] = digest
    return path


def read_json(path):
    return json.loads(track(path).read_text(encoding="utf-8-sig"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def normalized_rank(scores):
    """Independent NumPy ordinal ranks; exact ties prefer later column index."""
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite 2D score matrix")
    permutation = np.argsort(scores, axis=1, kind="stable")[:, ::-1]
    ordinal = np.argsort(permutation, axis=1, kind="stable")
    return (ordinal.astype(np.float64)+1)/scores.shape[1]


def hidden_features(state, normalized_x):
    """Explicit frozen Linear/ReLU encoder, no model construction or fitting."""
    x = torch.as_tensor(normalized_x, dtype=torch.float64)
    for number in (0, 2):
        weight = state[f"layers.{number}.weight"]
        bias = state[f"layers.{number}.bias"]
        if weight.dtype != torch.float64 or bias.dtype != torch.float64:
            raise AssertionError("The frozen encoder must use float64")
        x = torch.relu(F.linear(x, weight, bias))
    if x.shape != (len(normalized_x), 32) or not bool(torch.isfinite(x).all()):
        raise AssertionError("Invalid frozen hidden features")
    return x


def load_arrays(fold):
    folder = NEW/f"fold_{fold}/inner"
    for name in ("training_arrays.npz", "training_reference.json", "validation_arrays.npz", "split.json"):
        new_path = track(folder/name)
        old_path = track(OLD/f"fold_{fold}/inner"/name)
        if INPUTS[str(new_path)] != INPUTS[str(old_path)]:
            raise AssertionError(f"Expected byte-exact copied file: {new_path}")
    with np.load(folder/"training_arrays.npz") as bank:
        training = {name: bank[name].copy() for name in bank.files}
    with np.load(folder/"validation_arrays.npz") as bank:
        validation = {name: bank[name].copy() for name in bank.files}
    reference = read_json(folder/"training_reference.json")
    split = read_json(folder/"split.json")
    names = reference["feature_names"]
    if len(names) != 26 or names.index("PM25_lag1") != 20:
        raise AssertionError("Unexpected input feature schema")
    dates = pd.to_datetime(validation["dates"])
    if (len(dates) != 365 or dates.min() != pd.Timestamp(split["inner_validation_start"]) or
            dates.max() != pd.Timestamp(split["inner_validation_end"]) or
            dates.max() != pd.Timestamp(FOLDS[fold]) or not dates.is_unique or
            not np.array_equal(np.diff(dates.to_numpy()).astype("timedelta64[D]"), np.ones(364, dtype="timedelta64[D]"))):
        raise AssertionError("Unexpected inner validation dates")
    if (split["gap_days"] != 7 or reference["train_end"] != split["inner_fit_end"] or
            dates.min()-pd.Timestamp(reference["train_end"]) != pd.Timedelta(days=8)):
        raise AssertionError("Inner training/validation gap differs")
    n = len(training["y_raw"])
    if n != reference["n_real"] or n != split["n_inner_fit"] or n < K:
        raise AssertionError("Unexpected training eligibility/count")
    np.testing.assert_array_equal(training["endpoint_ids"], np.arange(7, reference["n_train_prefix"]))
    np.testing.assert_array_equal(validation["observed_lag1"], validation["X_raw"][:, names.index("PM25_lag1")])
    for which, bank in (("training", training), ("validation", validation)):
        if bank["X_raw"].shape != (len(bank["y_raw"]), 26):
            raise AssertionError(f"Unexpected {which} shape")
        if not all(np.isfinite(bank[key]).all() for key in ("X_raw", "y_raw")):
            raise AssertionError(f"Nonfinite {which} values")
    np.testing.assert_array_equal(training["X_normalized"], (training["X_raw"]-training["X_mean"])/training["X_scale"])
    x_train = training["X_normalized"]
    x_query = (validation["X_raw"]-training["X_mean"])/training["X_scale"]
    y_train, y_query = training["y_raw"], validation["y_raw"]
    phase_train = np.sign(y_train-training["X_raw"][:, names.index("PM25_lag1")])
    phase_query = np.sign(y_query-validation["observed_lag1"])
    target_ranks = normalized_rank(-np.abs(y_query[:, None]-y_train[None, :]))
    return dict(training=training, validation=validation, reference=reference, split=split,
                x_train=x_train, x_query=x_query, y_train=y_train, y_query=y_query,
                dates=dates, phase_train=phase_train, phase_query=phase_query,
                target_ranks=target_ranks, names=names)


def group_masks(bundle):
    y = bundle["y_query"]
    lag1 = bundle["validation"]["observed_lag1"]
    return dict(
        all=np.ones(len(y), dtype=bool), clean=y <= 75, high=y > 75,
        high_rise=(y > 75) & (y > lag1), high_fall=(y > 75) & (y < lag1),
        transition_down=(lag1 > 75) & (y <= 75),
    )


def diagnose_checkpoint(fold, seed, method, policy, bundle, choices, checkpoint_hashes):
    base = OLD if method == "MSE" else NEW
    relative = "best/model.pt" if policy == "selected" else "model.pt"
    checkpoint_path = track(base/f"fold_{fold}/inner/seed_{seed}"/method/relative)
    if INPUTS[str(checkpoint_path)] != checkpoint_hashes[fold, seed, method, policy]:
        raise AssertionError("Checkpoint differs from its pre-outer-training freeze receipt")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    epoch = int(saved["epochs_completed"])
    if epoch != (choices[fold, seed, method] if policy == "selected" else 200):
        raise AssertionError("Checkpoint epoch differs from the frozen policy")
    if saved["feature_names"] != bundle["names"]:
        raise AssertionError("Checkpoint feature names differ")
    np.testing.assert_array_equal(saved["X_mean"].numpy(), bundle["training"]["X_mean"])
    np.testing.assert_array_equal(saved["X_scale"].numpy(), bundle["training"]["X_scale"])
    with torch.no_grad():
        h_train = hidden_features(saved["model_state"], bundle["x_train"])
        h_query = hidden_features(saved["model_state"], bundle["x_query"])
        norm_train = torch.linalg.vector_norm(h_train, dim=1).numpy()
        norm_query = torch.linalg.vector_norm(h_query, dim=1).numpy()
        z_train = F.normalize(h_train, p=2, dim=1, eps=EPS)
        z_query = F.normalize(h_query, p=2, dim=1, eps=EPS)
        similarity = (z_query @ z_train.T).numpy()
    if not np.isfinite(similarity).all():
        raise AssertionError("Nonfinite cross-set cosine")
    feature_ranks = normalized_rank(similarity)
    rank_mse = np.mean((feature_ranks-bundle["target_ranks"])**2, axis=1)
    neighbors = np.argsort(similarity, axis=1, kind="stable")[:, ::-1][:, :K]
    neighbor_y = bundle["y_train"][neighbors]
    true_y = bundle["y_query"]
    neighbor_mean_bias = neighbor_y.mean(axis=1)-true_y
    top_cosine = np.take_along_axis(similarity, neighbors, axis=1)
    qframe = pd.DataFrame(dict(
        fold=fold, seed=seed, method=method, policy=policy, epoch=epoch,
        date=bundle["dates"].strftime("%Y-%m-%d"),
        observed_pm25=true_y, observed_lag1=bundle["validation"]["observed_lag1"],
        observed_phase=bundle["phase_query"].astype(int),
        neighbor_target_abs_distance=np.abs(neighbor_y-true_y[:, None]).mean(axis=1),
        neighbor_high_fraction=(neighbor_y > 75).mean(axis=1),
        neighbor_target_mean_minus_true=neighbor_mean_bias,
        neighbor_mean_target_abs_bias=np.abs(neighbor_mean_bias),
        neighbor_phase_mismatch_fraction=(bundle["phase_train"][neighbors] != bundle["phase_query"][:, None]).mean(axis=1),
        cross_set_rank_MSE=rank_mse, neighbor_mean_cosine=top_cosine.mean(axis=1),
        neighbor_zero_norm_fraction=(norm_train[neighbors] == 0).mean(axis=1),
        query_zero_norm=norm_query == 0, query_norm_below_eps=norm_query < EPS,
    ))
    bank_dir = OUT/"neighbor_banks"/f"fold_{fold}"/f"seed_{seed}"/method
    bank_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(bank_dir/f"{policy}.npz", query_dates=bundle["validation"]["dates"],
                        query_endpoint_ids=bundle["validation"]["endpoint_ids"],
                        train_neighbor_positions=neighbors.astype(np.int64),
                        train_neighbor_endpoint_ids=bundle["training"]["endpoint_ids"][neighbors],
                        neighbor_cosine=top_cosine, cross_set_rank_MSE=rank_mse,
                        train_hidden_norm=norm_train, query_hidden_norm=norm_query)
    rows = []
    for group, mask in group_masks(bundle).items():
        row = dict(fold=fold, seed=seed, method=method, policy=policy, epoch=epoch, group=group,
                   n_query=int(mask.sum()), n_train=len(norm_train), K=K,
                   n_train_zero_norm=int((norm_train == 0).sum()),
                   n_train_norm_below_eps=int((norm_train < EPS).sum()),
                   n_query_zero_norm=int((norm_query[mask] == 0).sum()),
                   n_query_norm_below_eps=int((norm_query[mask] < EPS).sum()),
                   checkpoint_path=str(checkpoint_path), checkpoint_sha256=INPUTS[str(checkpoint_path)],
                   inner_fit_end=bundle["reference"]["train_end"],
                   inner_validation_start=bundle["split"]["inner_validation_start"],
                   inner_validation_end=bundle["split"]["inner_validation_end"])
        for metric in METRIC_NAMES:
            row[metric] = float(qframe.loc[mask, metric].mean()) if mask.any() else float("nan")
        rows.append(row)
    print(json.dumps(dict(event="checkpoint_diagnosed", fold=fold, seed=seed, method=method,
                          policy=policy, epoch=epoch, train_zero_norm=int((norm_train == 0).sum()),
                          query_zero_norm=int((norm_query == 0).sum()))), flush=True)
    return qframe, rows


def freeze_metadata():
    old_freeze = read_json(OLD/"all_inner_decisions_frozen.json")
    new_freeze = read_json(NEW/"all_inner_decisions_frozen.json")
    if old_freeze["inner_fits"] != 18 or new_freeze["inner_fits"] != 9:
        raise AssertionError("Both inner studies must be completely frozen")
    if new_freeze["outer_predictions_so_far"] != 0 or new_freeze["outer_fits_so_far"] != 0:
        raise AssertionError("The new freeze receipt must predate all outer fits/predictions")
    choices, hashes = {}, {}
    for method, receipt in (("MSE", old_freeze), ("MSE_RankSim", new_freeze)):
        for row in receipt["decisions"]:
            if row.get("loss", row.get("method")) != method:
                continue
            key = (row["fold"], int(row["seed"]), method)
            choices[key] = int(row["selected_epoch"])
            hashes[key+("selected",)] = row["best_checkpoint_sha256"]
        for row in receipt["fit_counts_at_freeze"]:
            if row.get("loss", row.get("method")) != method:
                continue
            if row["stage"] != "inner":
                raise AssertionError("Freeze receipt includes an unexpected outer trajectory")
            key = (row["fold"], int(row["seed"]), method)
            hashes[key+("fixed200",)] = row["final_checkpoint_sha256"]
    if len(choices) != 18 or len(hashes) != 36:
        raise AssertionError("Expected 18 trajectories, 36 inner checkpoints")
    return choices, hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", help="Run the predeclared read-only diagnostic after inner freeze")
    args = parser.parse_args()
    if not args.run:
        parser.error("Explicit --run required")
    if OUT.exists():
        raise FileExistsError("Fresh diagnostics directory required; do not overwrite completed analysis")
    choices, checkpoint_hashes = freeze_metadata()
    track(__file__)
    OUT.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    query_frames, rows, split_rows = [], [], []
    with threadpool_limits(limits=1):
        for fold in FOLDS:
            bundle = load_arrays(fold)
            split_rows.append(dict(n_train=len(bundle["y_train"]), n_validation=len(bundle["y_query"]),
                                   **bundle["split"]))
            for seed in SEEDS:
                for method in METHODS:
                    for policy in POLICIES:
                        frame, selected_rows = diagnose_checkpoint(fold, seed, method, policy, bundle,
                                                                  choices, checkpoint_hashes)
                        query_frames.append(frame)
                        rows.extend(selected_rows)
    per_query = pd.concat(query_frames, ignore_index=True)
    per_seed = pd.DataFrame(rows)
    if len(per_query) != 36*365 or len(per_seed) != 36*6:
        raise AssertionError("Unexpected diagnostics row count")
    per_query.to_csv(OUT/"per_query_neighbors.csv", index=False)
    per_seed.to_csv(OUT/"per_seed_group_metrics.csv", index=False)
    group_keys = ["fold", "method", "policy", "group"]
    means = per_seed.groupby(group_keys, sort=False)[list(METRIC_NAMES)].agg(["mean", "std"]).reset_index()
    means.columns = ["_".join(filter(None, column)) for column in means.columns.to_flat_index()]
    means.to_csv(OUT/"group_metrics_mean_sd.csv", index=False)
    keys = ["fold", "seed", "policy", "group"]
    mse = per_seed.loc[per_seed.method.eq("MSE")]
    ranksim = per_seed.loc[per_seed.method.eq("MSE_RankSim")]
    paired = mse.merge(ranksim, on=keys, suffixes=("_MSE", "_RankSim"), validate="one_to_one")
    for metric in METRIC_NAMES:
        paired["delta_"+metric] = paired[metric+"_RankSim"]-paired[metric+"_MSE"]
    if len(paired) != 108:
        raise AssertionError("Incomplete same-policy seed pairing")
    paired.to_csv(OUT/"paired_same_policy_differences.csv", index=False)
    delta_names = ["delta_"+name for name in METRIC_NAMES]
    paired_means = paired.groupby(["fold", "policy", "group"], sort=False)[delta_names].agg(["mean", "std"]).reset_index()
    paired_means.columns = ["_".join(filter(None, column)) for column in paired_means.columns.to_flat_index()]
    paired_means.to_csv(OUT/"paired_same_policy_mean_sd.csv", index=False)
    pd.DataFrame(split_rows).to_csv(OUT/"inner_split_scope.csv", index=False)
    for path, digest in INPUTS.items():
        if sha(path) != digest:
            raise AssertionError(f"Read-only input changed: {path}")
    dump(OUT/"input_hashes.json", INPUTS)
    receipt = dict(
        status="passed", time=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        checkpoint_reads=36, unique_training_trajectories_referenced=18,
        actual_new_fits=0, optimizer_parameter_updates=0, new_GAN_fits=0, new_generated_rows=0,
        source_csv_numeric_rows_read=0, arrays="new run's byte-exact copies of old inner training/365-day validation arrays only",
        highest_numeric_date="2022-02-28", every_query_date_within_own_outer_training_prefix=True,
        checkpoint_selection_frozen_before_diagnostic=True, input_files_checked=len(INPUTS), input_files_unchanged=True,
        per_query_rows=len(per_query), per_seed_group_rows=len(per_seed), same_policy_pairs=len(paired),
        K=K, cosine_normalization="h/max(||h||2,1e-12)", include_all_training_rows_no_dedup=True,
        ties="stable ascending score then reverse; equal score prefers later original training position",
        phase="sign(true target minus observed lag1); +1 rise, -1 fall, 0 exact equality",
        groups={"clean":"target<=75", "high":"target>75", "high_rise":"target>75 and delta>0",
                "high_fall":"target>75 and delta<0", "transition_down":"lag1>75 and target<=75"},
        rank_diagnostic="for each validation query, mean squared difference of normalized ordinal ranks over ALL inner training points: cosine vs -absolute target distance",
        rank_diagnostic_equals_training_objective=False,
        rank_diagnostic_difference="cross-set rows, full fit set, no dedup, per-query neighbor mean; training uses within-batch unique-label rows and anchor sum",
        diagnostic_label_use_only=True, diagnostic_changes_predictor=False,
        not_independent_generalization_evidence=True, same_city_nested_folds=True,
        seeds_are_not_independent_datasets=True,
        metrics_direction="distance, abs_bias, phase_mismatch and rank_MSE lower indicates tighter label/phase neighborhoods; signed bias and high_fraction require group context",
    )
    dump(OUT/"diagnostic_audit.json", receipt)
    note = """# 隐藏表示诊断口径

读取36个已完成内层检查点（MSE和MSE＋RankSim，3期×3个seed×selected/fixed200）。没有新增训练、优化器更新、GAN或样本，没有读取源CSV数值。训练和365日内验证数组使用新实验中与上一轮字节一致的副本；最晚日期为2022-02-28。每个外层训练前缀内部单独使用自己的尺度和状态。

固定K=20，以最后一层ReLU后的32维表示计算验证到训练的余弦近邻。记录近邻标签平均绝对距离、高值占比、近邻标签均值减实际值及其绝对值、真实日变化方向不一致率。phase按实际浓度减lag1的正/负/零定义；它是诊断标签，不是推理输入。全部训练行参与本诊断，没有按标签去重复。

另计算每个验证点对全部训练点的归一化ordinal排序MSE：对比隐藏余弦排序和负标签绝对距离排序。相同分数时较后的训练位置优先。它是跨集合诊断，不等于训练时批内去重复、anchor求和的RankSim目标。即使该指标改善，也不能直接等同于高值预测改善或物化机制成立。

selected采用各方法此前冻结的内验证最小整体RMSE轮次，fixed200作相同轮次对照。内验证参与过选轮，这些结果不能当作独立泛化证据。每期三个seed共享同一批日期，均值和标准差描述初始化差异，不能视为三个独立数据集。

所有输入的SHA256记录在input_hashes.json，并在分析末逐项检查未变；diagnostic_audit.json记录读取范围、检查点数和零拟合审计。paired_same_policy_differences.csv的delta均为RankSim减MSE。标签距离、绝对偏差、phase不一致率和排序MSE通常越低越好；高值占比、带符号偏差必须结合分组解释。
"""
    (OUT/"诊断口径.md").write_text(note, encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
