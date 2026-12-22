"""Fixed epoch100 raw-bank C audit using training data only.

Formal execution requires the completed natural-reference experiment. The
script loads 27 existing generators, never fits models or scores validation /
test labels. Within a fold and seed, all three profiles receive identical seven
day histories and private noise. There is no AP class rejection in this audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import run_experiment as ex  # sklearn/scipy before torch on this runtime.
import full_environment_gan as joint
import gan_checkpoint_control as control
import diagnose_capped_fidelity as fidelity
import diagnose_class_consistency as prior_diagnostic
import natural_reference_losses as reference_losses
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "outputs" / "class_consistency_20261013"
DEFAULT_OUTPUT = ROOT / "outputs" / "natural_reference_20261014"
FOLDS = ["main", "historical_2020", "historical_2021"]
SEEDS = [42, 2026, 3407]
PROFILES = ["original_direction_baseline", "natural_reference_ri",
            "natural_reference_ri_sparse_means"]
DRAWS = 128
SEED_OFFSET = 27301
EPOCH = 100


def clean(value):
    return prior_diagnostic.clean(value)


def sha_array(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def weighted_statistics(frame, weights, prefix):
    """Population covariance/correlation; the full finite bank is mandatory."""
    if not len(frame) or not np.isfinite(frame[joint.FULL_NAMES].to_numpy(float)).all():
        return {f"{prefix}_{metric}_pm_{field}": None
                for metric in ["cov", "corr"] for field in ["ri", "di"]} | {
                    f"{prefix}_effective_sample_size": None}
    weights = np.asarray(weights, dtype=np.float64)
    if len(weights) != len(frame) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Finite full-bank row weights must align and carry positive mass.")
    weights = weights/weights.sum()
    pm = frame.PM25.to_numpy(float)
    stats = {f"{prefix}_effective_sample_size": float(1./np.dot(weights, weights))}
    for name, column in [("ri", "RI_proxy"), ("di", "DI")]:
        values = frame[column].to_numpy(float)
        stats[f"{prefix}_cov_pm_{name}"] = float(weights @ ((pm-weights@pm)*(values-weights@values)))
        stats[f"{prefix}_corr_pm_{name}"] = control.weighted_corr(pm, values, weights)
    return stats


def read_fold(out, name):
    folder, prep, train, real, ids, labels, quotas, _ = prior_diagnostic.read_training_fold(out, name)
    old_folder = OLD/f"fold_{name}"
    old_prep = fidelity.read_json(old_folder/"fold_preprocessing.json")
    for key in ["train_end", "n_train", "n_eligible", "full_minimum", "full_span", "maximum", "selection", "clustering"]:
        assert prep[key] == old_prep[key], (name, key, "old/new fold preparation mismatch")
    old_inventory = pd.read_csv(old_folder/"eligible_training_clusters.csv")
    np.testing.assert_array_equal(ids, old_inventory.endpoint_id.to_numpy(int))
    np.testing.assert_array_equal(labels, old_inventory.cluster.to_numpy(int))
    old_quotas = np.asarray(fidelity.read_json(old_folder/"quota_capped_inverse.json")["quotas"], dtype=int)
    np.testing.assert_array_equal(quotas, old_quotas)
    counts = np.bincount(labels, minlength=len(quotas))
    assert (quotas > 0).all() and (counts > 0).all(), "Every class needs real and quota support."
    normalized = ((train[joint.FULL_NAMES].to_numpy(float)-np.asarray(prep["full_minimum"]))/np.asarray(prep["full_span"])).astype(np.float32)
    assert normalized.shape == (prep["n_train"], len(joint.FULL_NAMES)) and np.isfinite(normalized).all()
    centers = pd.read_csv(folder/"cluster_centers.csv", float_precision="round_trip")
    return folder, prep, train, real, ids, labels, quotas, counts, normalized, centers


def checkpoint_path(out, fold, seed, profile):
    parent = OLD/f"fold_{fold}"/f"seed_{seed}"/"class_and_moments" if profile == PROFILES[0] else out/f"fold_{fold}"/f"seed_{seed}"/profile
    return parent/"checkpoints"/"epoch_100.pt"


def real_reference_statistics(real, labels, counts, quotas, fold):
    natural = np.full(len(real), 1./len(real))
    quota = quotas[labels]/counts[labels]
    quota /= quota.sum()
    return dict(fold=fold, n_real_eligible=len(real), n_classes=len(quotas),
                **weighted_statistics(real, natural, "real_natural_reference"),
                **weighted_statistics(real, quota, "real_quota_reference"))


def aggregate_outputs(summary, buckets):
    metrics = ["covered_active_classes", "matching_fraction_class_balanced", "matching_fraction_quota_weighted",
               "minimum_class_matching_fraction", "natural_reference_cov_pm_ri", "natural_reference_corr_pm_ri",
               "natural_reference_effective_sample_size", "quota_reference_cov_pm_ri", "quota_reference_corr_pm_ri",
               "quota_reference_corr_pm_di", "within_pm_std_ratio", "quota_weighted_pm_mean_shift",
               "quota_weighted_absolute_pm_class_mean_shift"]
    groups = summary.groupby(["fold", "profile"], sort=False)[metrics].agg(["mean", "std", "count"])
    groups.columns = ["_".join(c) for c in groups.columns]
    grouped = groups.reset_index()
    bucket_metrics = ["within_std_ratio", "quota_weighted_mean_shift", "quota_weighted_absolute_class_mean_shift"]
    b = buckets.groupby(["fold", "profile", "bucket", "field"], sort=False)[bucket_metrics].agg(["mean", "std", "count"])
    b.columns = ["_".join(c) for c in b.columns]
    return grouped, b.reset_index()


def write_report(destination, grouped, grouped_buckets, references, checks):
    coverage = grouped[["fold", "profile", "covered_active_classes_mean", "matching_fraction_quota_weighted_mean",
                        "natural_reference_corr_pm_ri_mean", "quota_reference_corr_pm_ri_mean", "quota_reference_corr_pm_di_mean"]]
    width = grouped[["fold", "profile", "within_pm_std_ratio_mean", "quota_weighted_pm_mean_shift_mean",
                     "quota_weighted_absolute_pm_class_mean_shift_mean"]]
    rare = grouped_buckets[(grouped_buckets.bucket == "moment_excluded_N_lt_10") &
                           grouped_buckets.field.isin(["NO2", "MDA8", "RI_proxy"])]
    rare = rare[["fold", "profile", "field", "quota_weighted_mean_shift_mean", "quota_weighted_absolute_class_mean_shift_mean"]]
    lines = ["# 自然频率 RI 约束：原始生成 C 库训练审计", "",
        "本报告仅诊断固定 epoch 100 的 27 个已有生成器（3 折 × 3 种子 × 3 方法）。没有训练、预测器拟合、验证或测试误差计算，也没有检查点选择。", "",
        "原始 C 库在 AP 类别拒绝之前审计，每个请求类固定 128 个输出。同一折、同一种子下三种方法使用完全相同的 7 天真实训练历史和噪声；NumPy 和 torch 均使用私有随机数生成器。", "",
        "自然分布权重为 Ni/128，配额分布权重为 quota_i/128，各自在所有 C 库输出中归一。Ni 为可构造历史的真实训练端点数。训练时的 Ni/quota_i 权重不能直接用于每类同为 128 个样本的 C 库，否则会重复重加权。", "",
        "完整有限 C 库的方向统计使用生成器原始 FULL21 float32 数值升为 float64，未筛除类别错配样本。类内均值与方差诊断复用前轮函数，并在 float64 重算 WS、DI、RI 代数恒等式。非有限输出保留，整体方向指标留空，不能通过删除失败行得到成功结论。", "",
        "真实训练参考分布：", "", pd.DataFrame(references).to_markdown(index=False, floatfmt=".4f"), "",
        "三种子的原始类别覆盖与方向均值：", "", coverage.to_markdown(index=False, floatfmt=".4f"), "",
        "PM2.5 类内宽度与类均值漂移：", "", width.to_markdown(index=False, floatfmt=".4f"), "",
        "Ni < 10 类的化学均值净漂移与各类绝对漂移（配额加权）：", "", rare.to_markdown(index=False, floatfmt=".4f"), "",
        "宽度为配额加权类内人口方差的平方根之比；参考仍是各请求类的真实训练端点。原始 C 库每类 128 个输出，另存有限抽样期望宽度作为辅助参考。均值净漂移可能相互抵消，绝对类均值漂移用于显示这种抵消。", "",
        "自然频率下 RI 正向成功不能替代交底书原始配额分布下的 RI 正向成功。DI 配额分布方向继续单独报告。自然频率校正保留类别比例，并不保证完整化学分布、化学动力学或物质守恒；MDA8 仍是 RI 的代理。", "",
        "这些是原始生成器诊断，未混入接受集合，不能据此宣称预测误差或独立泛化改善。三种子标准差属于描述性离散度，非置信区间。", "",
        f"推理期间 {len(checks)} 个生成器参数/缓冲区、映射、检查点文件及训练模式均核对不变。全进程 CPU/CUDA torch 与全局 NumPy RNG 前后核对不变。", ""]
    (destination/"自然频率约束_原始生成训练审计.md").write_text("\n".join(lines), encoding="utf-8")


def run(out, destination, device):
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    numpy_rng = np.random.get_state()
    records, bucket_rows, class_rows, pair_rows, inventories, checks, references = [], [], [], [], [], [], []
    training_inputs = []
    for name in FOLDS:
        folder, prep, train, real, ids, labels, quotas, counts, normalized, centers = read_fold(out, name)
        active = np.flatnonzero(quotas)
        references.append(real_reference_statistics(real, labels, counts, quotas, name))
        training_inputs.append(dict(fold=name, train_end=prep["train_end"], maximum_converted_date=int(train.Date.max()),
            training_rows=len(train), eligible_rows=len(real), eligible_counts=counts.tolist(), quotas=quotas.tolist(),
            preprocessing_sha256=fidelity.sha(folder/"fold_preprocessing.json"),
            inventory_sha256=fidelity.sha(folder/"eligible_training_clusters.csv"),
            quota_sha256=fidelity.sha(folder/"quota_capped_inverse.json")))
        mapping = joint.FullEnvironmentalMap(prep["full_minimum"], prep["full_span"], prep["maximum"]).to(device)
        map_hash = prior_diagnostic.state_hash(mapping)
        for seed in SEEDS:
            private_seed = seed+SEED_OFFSET
            rng = np.random.default_rng(private_seed)
            chosen = np.concatenate([rng.choice(np.flatnonzero(labels == c), DRAWS, replace=True) for c in active])
            requested = np.repeat(active, DRAWS).astype(np.int64)
            endpoint_ids = ids[chosen]
            context = torch.tensor(np.stack([normalized[t-7:t, :len(joint.PRIMITIVES)] for t in endpoint_ids]), device=device)
            assert context.shape == (len(requested), 7, len(joint.PRIMITIVES))
            inventory = dict(fold=name, seed=seed, bank="C_fixed_raw_probe", private_seed=private_seed,
                draws_per_class=DRAWS, active_classes=active.tolist(), requested_classes=requested.tolist(),
                endpoint_ids=endpoint_ids.tolist(), maximum_endpoint_date=int(train.Date.iloc[endpoint_ids].max()),
                maximum_history_date=int(train.Date.iloc[endpoint_ids-1].max()), train_end=prep["train_end"],
                window=7, context_sha256=sha_array(context.cpu().numpy()), no_class_rejection=True)
            noise = None
            for profile in PROFILES:
                path = checkpoint_path(out, name, seed, profile)
                file_hash = fidelity.sha(path)
                fork_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
                with torch.random.fork_rng(devices=fork_devices):
                    g, cfg = control.load_checkpoint(path, SimpleNamespace(device=device))
                assert cfg["window"] == 7, (name, seed, profile, cfg["window"])
                if noise is None:
                    # CPU private noise is identical across CPU/GPU execution.
                    generator = torch.Generator(device="cpu").manual_seed(private_seed)
                    noise_cpu = torch.randn(len(requested), cfg["noise_dim"], generator=generator)
                    noise = noise_cpu.to(device)
                    inventory.update(noise_dim=cfg["noise_dim"], noise_sha256=sha_array(noise_cpu.numpy()))
                assert noise.shape[1] == cfg["noise_dim"]
                before = prior_diagnostic.state_hash(g)
                modes = [(module, module.training) for module in g.modules()]
                g.eval()
                pieces = []
                try:
                    with torch.no_grad():
                        for start in range(0, len(requested), 512):
                            stop = min(start+512, len(requested))
                            regime = torch.tensor(requested[start:stop], dtype=torch.long, device=device)
                            _, raw = mapping(g(context[start:stop], noise[start:stop], regime))
                            pieces.append(raw.detach().cpu().numpy().astype(np.float32, copy=False))
                finally:
                    for module, mode in modes:
                        module.training = mode
                raw_values = np.concatenate(pieces)
                assert raw_values.shape == (len(requested), len(joint.FULL_NAMES)) and raw_values.dtype == np.float32
                frame = pd.DataFrame(raw_values, columns=joint.FULL_NAMES)
                finite = np.isfinite(raw_values).all(1)
                assigned = np.full(len(requested), -1, dtype=np.int64)
                assigned[finite] = ex.classify_generated(frame.loc[finite], prep["selection"]["selected"], centers, prep["clustering"])
                matching = finite & (requested == assigned)
                frame["requested_cluster"], frame["assigned_cluster"] = requested, assigned
                frame["raw_finite"] = finite
                metadata = dict(fold=name, seed=seed, profile=profile, checkpoint_strategy="final", checkpoint_epoch=EPOCH,
                    bank="C_fixed_raw_probe", pre_class_rejection=True, source_checkpoint=str(path),
                    source_sha256=file_hash, raw_output_sha256=sha_array(raw_values), draws_per_active_class=DRAWS)
                raw_path = destination/"raw_samples"/f"{name}_seed{seed}_{profile}.csv"
                frame.to_csv(raw_path, index=False)
                # Explicitly keep full nonfinite raw rows above; moment summaries
                # mark finite coverage separately and never imply gate success.
                audit_frame = prior_diagnostic.derived(frame.loc[finite])
                buckets, details = prior_diagnostic.class_and_bucket_statistics(
                    audit_frame, real, labels, quotas, metadata, reference_draws_per_class=DRAWS)
                for row in details:
                    c = row["cluster"]
                    row["class_matching_fraction"] = float(matching[requested == c].mean())
                    row["raw_finite_fraction"] = float(finite[requested == c].mean())
                    row["expected_raw_draws"] = DRAWS
                bucket_rows.extend(buckets)
                class_rows.extend(details)
                for c in active:
                    for a in np.unique(assigned[requested == c]):
                        pair_rows.append(dict(**metadata, requested_cluster=int(c), assigned_cluster=int(a),
                                              raw_count=int(((requested == c)&(assigned == a)).sum())))
                proposal_counts = np.full(len(quotas), DRAWS, dtype=float)
                natural_w = reference_losses.natural_reference_weights(requested, counts, proposal_counts)
                quota_w = quotas[requested]/DRAWS
                quota_w /= quota_w.sum()
                match_rates = np.array([matching[requested == c].mean() for c in active])
                pm = next(r for r in buckets if r["bucket"] == "all" and r["field"] == "PM25")
                record = dict(**metadata, active_classes=len(active), raw_probe_rows=len(requested), finite_fraction=float(finite.mean()),
                    covered_active_classes=int((match_rates > 0).sum()), whole_active_class_coverage=bool((match_rates > 0).all()),
                    minimum_class_matching_fraction=float(match_rates.min()), matching_fraction_class_balanced=float(matching.mean()),
                    matching_fraction_quota_weighted=float((quotas[active]/quotas.sum())@match_rates),
                    matching_fraction_natural_weighted=float((counts[active]/counts.sum())@match_rates),
                    within_pm_std_ratio=pm["within_std_ratio"], quota_weighted_pm_mean_shift=pm["quota_weighted_mean_shift"],
                    quota_weighted_absolute_pm_class_mean_shift=pm["quota_weighted_absolute_class_mean_shift"],
                    **weighted_statistics(frame, natural_w, "natural_reference"),
                    **weighted_statistics(frame, quota_w, "quota_reference"),
                    **weighted_statistics(frame, np.full(len(frame), 1./len(frame)), "class_balanced"))
                for field in ["NO2", "MDA8", "RI_proxy"]:
                    rare = next(r for r in buckets if r["bucket"] == "moment_excluded_N_lt_10" and r["field"] == field)
                    key = field.lower()
                    record[f"rare_{key}_net_mean_shift"] = rare["quota_weighted_mean_shift"]
                    record[f"rare_{key}_absolute_class_mean_shift"] = rare["quota_weighted_absolute_class_mean_shift"]
                records.append(record)
                after, after_file, after_map = prior_diagnostic.state_hash(g), fidelity.sha(path), prior_diagnostic.state_hash(mapping)
                assert before == after and file_hash == after_file and map_hash == after_map
                assert all(module.training == mode for module, mode in modes)
                checks.append(dict(fold=name, seed=seed, profile=profile, checkpoint_epoch=EPOCH,
                    generator_state_before=before, generator_state_after=after, generator_state_unchanged=True,
                    mapping_state_before=map_hash, mapping_state_after=after_map, mapping_state_unchanged=True,
                    checkpoint_sha256_before=file_hash, checkpoint_sha256_after=after_file, checkpoint_unchanged=True,
                    module_training_modes_unchanged=True))
                print(f"raw_C fold={name} seed={seed} profile={profile} coverage={record['covered_active_classes']}/{len(active)} natural_RI={record['natural_reference_corr_pm_ri']} quota_RI={record['quota_reference_corr_pm_ri']}", flush=True)
                del g
            inventories.append(inventory)
    assert torch.equal(cpu_rng, torch.get_rng_state()), "Global CPU torch RNG changed."
    assert all(torch.equal(a, b) for a, b in zip(cuda_rng, torch.cuda.get_rng_state_all() if cuda_rng else [])), "Global CUDA torch RNG changed."
    after_np = np.random.get_state()
    assert numpy_rng[0] == after_np[0] and np.array_equal(numpy_rng[1], after_np[1]) and numpy_rng[2:] == after_np[2:], "Global NumPy RNG changed."
    assert len(records) == len(checks) == 27
    summary, buckets = pd.DataFrame(records), pd.DataFrame(bucket_rows)
    grouped, grouped_buckets = aggregate_outputs(summary, buckets)
    tables = {"raw_probe_summary.csv": summary, "raw_probe_buckets.csv": buckets,
        "raw_probe_by_class_field.csv": pd.DataFrame(class_rows),
        "raw_requested_assigned_counts.csv": pd.DataFrame(pair_rows),
        "raw_three_seed_summary.csv": grouped, "raw_three_seed_bucket_summary.csv": grouped_buckets,
        "real_natural_and_quota_reference.csv": pd.DataFrame(references)}
    for filename, table in tables.items():
        table.to_csv(destination/filename, index=False)
    fidelity.write_json(destination/"raw_probe_inventory_C.json", clean(inventories))
    fidelity.write_json(destination/"raw_probe_mutation_checks.json", checks)
    fidelity.write_json(destination/"training_input_audit.json", training_inputs)
    write_report(destination, grouped, grouped_buckets, references, checks)
    conclusions = []
    for name in FOLDS:
        for profile in PROFILES:
            group = summary[(summary.fold == name)&(summary.profile == profile)]
            conclusions.append(dict(fold=name, profile=profile, seeds=len(group),
                finite_complete_banks=int((group.finite_fraction == 1.).sum()),
                complete_AP_cover_banks=int(group.whole_active_class_coverage.sum()),
                natural_RI_nonnegative_banks=int((group.natural_reference_cov_pm_ri >= 0).sum()),
                quota_RI_nonnegative_banks=int((group.quota_reference_cov_pm_ri >= 0).sum()),
                quota_DI_nonpositive_banks=int((group.quota_reference_cov_pm_di <= 0).sum()),
                matching_fraction_quota_weighted_mean=float(group.matching_fraction_quota_weighted.mean()),
                within_pm_std_ratio_mean=float(group.within_pm_std_ratio.mean()),
                rare_ri_absolute_shift_mean=float(group.rare_ri_proxy_absolute_class_mean_shift.mean()),
                raw_fidelity_only=True))
    fidelity.write_json(destination/"raw_diagnostic_conclusions.json", clean(conclusions))
    fidelity.write_json(destination/"natural_reference_raw_diagnostics_complete.json", dict(completed=True,
        generators_audited=27, checkpoints_epoch=100, raw_draws_per_active_class=DRAWS,
        raw_rows_saved=int(summary.raw_probe_rows.sum()), accepted_sets_audited=0,
        generator_state_unchanged=True, mapping_state_unchanged=True, checkpoints_unchanged=True,
        cpu_rng_unchanged=True, cuda_rng_unchanged=True, numpy_global_rng_unchanged=True,
        new_gan_trainings=0, new_predictor_fits=0, validation_or_test_labels_scored=0,
        no_checkpoint_selection=True, source_csv_sha256=fidelity.sha(ROOT/"data"/"supplied_data.csv"),
        script_sha256=fidelity.sha(Path(__file__))))
    print("Raw training-only natural reference audit complete: 27 generators, no fits/scores.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    out = args.output.resolve()
    marker = out/"natural_reference_complete.json"
    if not marker.exists() or not fidelity.read_json(marker).get("completed"):
        raise RuntimeError("Complete natural-reference experiment before formal raw diagnostics.")
    old_marker = OLD/"class_consistency_complete.json"
    if not old_marker.exists() or not fidelity.read_json(old_marker).get("completed"):
        raise RuntimeError("Original-direction baseline is incomplete.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    protocol = fidelity.read_json(out/"protocol_before_training.json")["protocol"]
    assert fidelity.sha(ROOT/"data"/"supplied_data.csv") == protocol["source_csv_sha256"]
    # Fail before producing any official diagnostic output if a checkpoint is missing.
    for fold in FOLDS:
        for seed in SEEDS:
            for profile in PROFILES:
                if not checkpoint_path(out, fold, seed, profile).is_file():
                    raise FileNotFoundError(checkpoint_path(out, fold, seed, profile))
    destination = out/"train_only_raw_diagnostics"
    destination.mkdir(exist_ok=True)
    (destination/"raw_samples").mkdir(exist_ok=True)
    frozen = dict(folds=FOLDS, seeds=SEEDS, profiles=PROFILES, fixed_epoch=100,
        actual_generators=27, no_class_rejection=True, draws_per_active_class=DRAWS,
        private_seed_offset=SEED_OFFSET, window=7, noise_rng="Private CPU torch generator, same noise across profiles",
        full_values="Original generated FULL21 float32; saved without class rejection",
        covariance_values="FULL21 float32 lifted to float64", moment_values="Primitives float32 lifted; identities recalculated float64",
        natural_raw_weights="Ni / actual raw draws per requested class = Ni / 128",
        quota_raw_weights="quota_i / actual raw draws per requested class = quota_i / 128",
        source_csv_sha256=fidelity.sha(ROOT/"data"/"supplied_data.csv"), script_sha256=fidelity.sha(Path(__file__)),
        no_model_training=True, no_predictor_fits=True, no_checkpoint_selection=True,
        no_accepted_set_audit=True, validation_or_test_labels_scored=0, device=args.device)
    frozen_path = destination/"diagnostic_protocol_before_analysis.json"
    if frozen_path.exists():
        assert fidelity.read_json(frozen_path) == frozen, "Diagnostic protocol changed; use a new output directory."
    else:
        fidelity.write_json(frozen_path, frozen)
    torch.set_num_threads(4)
    run(out, destination, torch.device(args.device))


if __name__ == "__main__":
    main()
