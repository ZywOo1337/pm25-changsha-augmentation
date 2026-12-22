"""Training-only diagnosis of nested AP consistency / class-moment losses.

Formal execution requires the experiment completion marker. No validation or
test labels are converted, no model is fitted, and no checkpoint is selected.
Accepted sets include unavailable and partial results. Fixed raw bank C is
shared within a fold/seed across profiles and checkpoints before rejection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

# The established sklearn/scipy imports must precede torch on this runtime.
import run_experiment as ex
import full_environment_gan as joint
import gan_checkpoint_control as control
import diagnose_capped_fidelity as fidelity
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "outputs" / "capped_recon2_physics_20261013"
FIELDS = ["PM25", "NO2", "MDA8", "RI_proxy", "DI"]
FOLDS = ["main", "historical_2020", "historical_2021"]
SEEDS = [42, 2026, 3407]
PROFILES = ["baseline", "class_only", "class_and_moments"]
BUCKETS = ["all", "moment_eligible_N_ge_10", "moment_excluded_N_lt_10"]


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def finite_number(value):
    return float(value) if value is not None and np.isfinite(value) else None


def derived(frame):
    frame = frame.copy()
    # Raw primitives are restored to their generator float32 values upstream;
    # identity columns are recomputed in float64 for chemistry/domain audits.
    frame["WS"] = np.hypot(frame.U10.to_numpy(float), frame.V10.to_numpy(float))
    frame["DI"] = frame.BLH.to_numpy(float) * frame.WS.to_numpy(float)
    frame["RI_proxy"] = frame.NO2.to_numpy(float) + frame.MDA8.to_numpy(float)
    return frame


def class_and_bucket_statistics(frame, real, labels, quotas, metadata, reference_draws_per_class=None):
    """Population variance and shifts, with missing classes explicit.

    Bucket weights renormalize the prescribed quotas within the bucket; they
    never renormalize away a missing generated class. Unavailable aggregate
    moments remain null when any requested class in that bucket is absent.
    """
    counts = np.bincount(labels, minlength=len(quotas))
    active = np.flatnonzero(quotas)
    generated_labels = frame.requested_cluster.to_numpy(int)
    class_rows = []
    for c in active:
        actual = real.loc[labels == c]
        synthetic = frame.loc[generated_labels == c]
        for field in FIELDS:
            actual_values = actual[field].to_numpy(float)
            fake_values = synthetic[field].to_numpy(float)
            real_mean = float(actual_values.mean())
            real_std = float(actual_values.std(ddof=0))
            fake_mean = float(fake_values.mean()) if len(fake_values) else None
            fake_std = float(fake_values.std(ddof=0)) if len(fake_values) else None
            class_rows.append(dict(**metadata, cluster=int(c), field=field,
                quota=int(quotas[c]), eligible_real_count=int(counts[c]),
                generated_count=len(fake_values), moment_loss_eligible=bool(counts[c] >= 10),
                real_mean=real_mean, real_population_std=real_std,
                generated_mean=fake_mean, generated_population_std=fake_std,
                mean_shift=None if fake_mean is None else fake_mean-real_mean,
                std_ratio=None if fake_std is None or real_std <= 1e-12 else fake_std/real_std))
    details = pd.DataFrame(class_rows)
    summaries = []
    for bucket in BUCKETS:
        members = active if bucket == "all" else active[counts[active] >= 10] if bucket == BUCKETS[1] else active[counts[active] < 10]
        mass = int(quotas[members].sum())
        for field in FIELDS:
            table = details[(details.field == field) & details.cluster.isin(members)]
            present = table.generated_count.to_numpy(int) > 0
            weights = table.quota.to_numpy(float)/mass if mass else np.array([])
            represented = bool(mass and present.all())
            real_within = float(np.sqrt(weights @ np.square(table.real_population_std))) if mass else None
            reference_counts = table.quota.to_numpy(float) if reference_draws_per_class is None else np.full(len(table), reference_draws_per_class, dtype=float)
            expected = float(np.sqrt(weights @ ((1.-1./reference_counts)*np.square(table.real_population_std)))) if mass else None
            generated_within = float(np.sqrt(weights @ np.square(table.generated_population_std.to_numpy(float)))) if represented else None
            shift = float(weights @ table.mean_shift.to_numpy(float)) if represented else None
            absolute_shift = float(weights @ np.abs(table.mean_shift.to_numpy(float))) if represented else None
            summaries.append(dict(**metadata, bucket=bucket, field=field,
                bucket_classes=len(members), bucket_requested_quota=mass,
                bucket_quota_fraction=mass/quotas.sum(),
                bucket_represented_classes=int(present.sum()),
                bucket_all_classes_represented=represented,
                bucket_represented_quota_fraction=float(table.loc[present, "quota"].sum()/mass) if mass else None,
                bucket_generated_count=int(table.generated_count.sum()),
                real_within_population_std_rms=real_within,
                generated_within_population_std_rms=generated_within,
                finite_quota_expected_bootstrap_std_rms=expected,
                finite_variance_reference_count="Prescribed per-class quota" if reference_draws_per_class is None else f"{reference_draws_per_class} draws per active class",
                within_std_ratio=None if generated_within is None or not real_within or real_within <= 1e-12 else generated_within/real_within,
                within_std_ratio_vs_finite_quota_expected_bootstrap=None if generated_within is None or not expected or expected <= 1e-12 else generated_within/expected,
                quota_weighted_mean_shift=shift,
                quota_weighted_absolute_class_mean_shift=absolute_shift))
    return summaries, class_rows


def covariance_audit(real, labels, quotas, metadata):
    """Exact law-of-total-covariance and Cauchy-Schwarz feasible upper bound.

    A negative real covariance need not make univariate class moments
    impossible: within-class cross-covariance can change. The upper bound
    diagnoses impossibility only if it remains negative with exact means/std.
    """
    counts = np.bincount(labels, minlength=len(quotas))
    active = np.flatnonzero(quotas)
    summaries, details = [], []
    for c in active:
        frame = real.loc[labels == c]
        y = frame.PM25.to_numpy(float)
        for field in ["NO2", "MDA8", "RI_proxy", "DI"]:
            x = frame[field].to_numpy(float)
            covariance = float(np.mean((y-y.mean())*(x-x.mean())))
            details.append(dict(**metadata, cluster=int(c), field=field,
                eligible_real_count=int(counts[c]), quota=int(quotas[c]),
                moment_loss_eligible=bool(counts[c] >= 10),
                pm_mean=float(y.mean()), field_mean=float(x.mean()),
                pm_population_std=float(y.std(ddof=0)), field_population_std=float(x.std(ddof=0)),
                within_class_population_covariance=covariance,
                within_class_correlation=fidelity_control_corr(y, x, np.full(len(y), 1./len(y)))))
    table = pd.DataFrame(details)
    for bucket in BUCKETS:
        members = active if bucket == "all" else active[counts[active] >= 10] if bucket == BUCKETS[1] else active[counts[active] < 10]
        mass = int(quotas[members].sum())
        for field in ["NO2", "MDA8", "RI_proxy", "DI"]:
            rows = table[(table.field == field) & table.cluster.isin(members)]
            if not mass:
                summaries.append(dict(**metadata, bucket=bucket, field=field,
                    quota_fraction=0., classes=0, status="empty bucket"))
                continue
            w = rows.quota.to_numpy(float)/mass
            ym, xm = rows.pm_mean.to_numpy(float), rows.field_mean.to_numpy(float)
            ys, xs = rows.pm_population_std.to_numpy(float), rows.field_population_std.to_numpy(float)
            within = float(w @ rows.within_class_population_covariance.to_numpy(float))
            between = float(w @ ((ym-w@ym)*(xm-w@xm)))
            covariance = within+between
            product_bound = float(w @ (ys*xs))
            total_y_variance = float(w @ (ys**2+(ym-w@ym)**2))
            total_x_variance = float(w @ (xs**2+(xm-w@xm)**2))
            corr = covariance/np.sqrt(total_y_variance*total_x_variance) if total_y_variance*total_x_variance > 1e-24 else None
            summaries.append(dict(**metadata, bucket=bucket, field=field,
                quota_fraction=mass/quotas.sum(), classes=len(members), status="available",
                real_quota_weighted_covariance=covariance, real_quota_weighted_correlation=corr,
                real_within_covariance=within, real_between_class_covariance=between,
                exact_mean_std_covariance_lower_bound=between-product_bound,
                exact_mean_std_covariance_upper_bound=between+product_bound,
                real_has_requested_sign=bool(covariance <= 0) if field == "DI" else bool(covariance >= 0) if field == "RI_proxy" else None,
                exact_means_std_requested_sign_impossible=bool(between-product_bound > 0) if field == "DI" else bool(between+product_bound < 0) if field == "RI_proxy" else None,
                required_within_covariance_to_cross_zero=-between,
                bound_is_necessary_only=True))
    for bucket in BUCKETS:
        rows={r["field"]:r for r in summaries if r["bucket"]==bucket}
        if rows["RI_proxy"]["status"]=="available":
            for field in ["real_quota_weighted_covariance", "real_within_covariance", "real_between_class_covariance"]:
                assert np.isclose(rows["RI_proxy"][field], rows["NO2"][field]+rows["MDA8"][field], rtol=1e-12, atol=1e-10), (bucket, field)
    return summaries, details


def fidelity_control_corr(a, b, w):
    return control.weighted_corr(a, b, w)


def state_hash(module):
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(key.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def source_rows(out):
    quality = pd.read_csv(out/"accepted_quality.csv", float_precision="round_trip")
    assert len(quality) == 36
    quality["source_folder"] = [str(out/f"fold_{r.fold}"/f"seed_{int(r.seed)}"/r.profile/r.checkpoint_strategy) for r in quality.itertuples()]
    old = pd.read_csv(out/"reference_gan_quality.csv", float_precision="round_trip")
    assert len(old) == 18
    rows = pd.concat([old, quality], ignore_index=True)
    assert len(rows) == 54
    assert set(rows.profile) == set(PROFILES)
    return rows


def read_training_fold(out, name):
    folder = out/f"fold_{name}"
    prep = fidelity.read_json(folder/"fold_preprocessing.json")
    train = fidelity.load_train_only(ROOT/"data"/"supplied_data.csv", prep["train_end"])
    inventory = pd.read_csv(folder/"eligible_training_clusters.csv")
    ids, labels = inventory.endpoint_id.to_numpy(int), inventory.cluster.to_numpy(int)
    quotas = np.asarray(fidelity.read_json(folder/"quota_capped_inverse.json")["quotas"], dtype=int)
    assert len(train) == prep["n_train"] and len(ids) == prep["n_eligible"]
    assert train.Date.max() <= int(prep["train_end"].replace("-", ""))
    real = derived(train.iloc[ids].reset_index(drop=True))
    scale = np.maximum(train[joint.PRIMITIVES].to_numpy(float).std(axis=0, ddof=0), 1e-8)
    return folder, prep, train, real, ids, labels, quotas, scale


def checkpoint_path(row):
    epoch = finite_number(row.checkpoint_epoch)
    return None if epoch is None else Path(row.source_folder).parent/"checkpoints"/f"epoch_{int(epoch):03d}.pt"


def metadata(row, source_sha=None):
    return dict(fold=row.fold, seed=int(row.seed), profile=row.profile,
        checkpoint_strategy=row.checkpoint_strategy, checkpoint_epoch=finite_number(row.checkpoint_epoch),
        upstream_quota_complete=bool(row.quota_complete), upstream_physics_passed=bool(row.passed),
        source_folder=row.source_folder, source_sha256=source_sha)


def raw_bank_analysis(out, sources, destination, primary_only):
    """Use only primitive histories from the already cutoff training frame."""
    process_rng = torch.get_rng_state().clone()
    summaries, buckets, class_rows, inventories, mutation_checks = [], [], [], [], []
    for name in FOLDS:
        folder, prep, train, real, ids, labels, quotas, scale = read_training_fold(out, name)
        active = np.flatnonzero(quotas)
        centers = pd.read_csv(folder/"cluster_centers.csv", float_precision="round_trip")
        normalized = ((train[joint.FULL_NAMES].to_numpy(float)-np.asarray(prep["full_minimum"]))/np.asarray(prep["full_span"])).astype(np.float32)
        mapping = joint.FullEnvironmentalMap(prep["full_minimum"], prep["full_span"], prep["maximum"])
        map_hash = state_hash(mapping)
        for seed in SEEDS:
            private_seed = seed+27301
            rng = np.random.default_rng(private_seed)
            chosen = np.concatenate([rng.choice(np.flatnonzero(labels==c), size=128, replace=True) for c in active])
            requested = np.repeat(active, 128)
            endpoint_ids = ids[chosen]
            cohort = sources[(sources.fold==name) & (sources.seed==seed)]
            finals = cohort[cohort.checkpoint_strategy=="final"]
            assert len(finals) == 3
            context = noise = None
            inventory = dict(fold=name, seed=seed, bank="C_fixed_raw_probe", private_seed=private_seed,
                draws_per_active_class=128, active_classes=active.tolist(), requested_classes=requested.tolist(),
                endpoint_ids=endpoint_ids.tolist(), maximum_endpoint_date=int(train.Date.iloc[endpoint_ids].max()),
                train_end=prep["train_end"], no_rejection=True, checkpoint_aliases=[])
            seen = {}
            order = ["final"] if primary_only else ["final", "training_selected"]
            for profile in PROFILES:
                for strategy in order:
                    row = cohort[(cohort.profile==profile)&(cohort.checkpoint_strategy==strategy)].iloc[0]
                    path = checkpoint_path(row)
                    if path is None:
                        inventory["checkpoint_aliases"].append(dict(profile=profile, strategy=strategy, epoch=None, status="unavailable"))
                        continue
                    key = (profile, int(row.checkpoint_epoch))
                    if key in seen:
                        origin = seen[key]
                        for collection in [summaries, buckets, class_rows]:
                            additions = [dict(r, checkpoint_strategy=strategy, source_folder=row.source_folder,
                                raw_inference_reused=True, raw_inference_reused_from=origin) for r in collection
                                if r["fold"]==name and r["seed"]==seed and r["profile"]==profile and r["checkpoint_strategy"]==origin]
                            collection.extend(additions)
                        inventory["checkpoint_aliases"].append(dict(profile=profile, strategy=strategy, epoch=int(row.checkpoint_epoch), copied_from=origin))
                        continue
                    before_sha = fidelity.sha(path)
                    with torch.random.fork_rng(devices=[]):
                        g, cfg = control.load_checkpoint(path, SimpleNamespace(device=torch.device("cpu")))
                    if context is None:
                        context = torch.tensor(np.stack([normalized[t-cfg["window"]:t, :len(joint.PRIMITIVES)] for t in endpoint_ids]))
                        generator = torch.Generator(device="cpu").manual_seed(private_seed)
                        noise = torch.randn(len(chosen), cfg["noise_dim"], generator=generator)
                        inventory.update(window=cfg["window"], noise_dim=cfg["noise_dim"],
                            noise_sha256=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
                            context_sha256=hashlib.sha256(context.numpy().tobytes()).hexdigest())
                    assert context.shape[1] == cfg["window"] and noise.shape[1] == cfg["noise_dim"]
                    before_state = state_hash(g)
                    modes = [(module, module.training) for module in g.modules()]
                    g.eval()
                    try:
                        pieces=[]
                        with torch.no_grad():
                            for start in range(0, len(chosen), 512):
                                stop=min(start+512, len(chosen))
                                regime=torch.tensor(requested[start:stop], dtype=torch.long)
                                _, raw=mapping(g(context[start:stop], noise[start:stop], regime))
                                pieces.append(raw.numpy())
                        frame = pd.DataFrame(np.concatenate(pieces), columns=joint.FULL_NAMES)
                    finally:
                        for module, mode in modes:
                            module.training=mode
                    frame["requested_cluster"]=requested
                    finite=np.isfinite(frame[joint.FULL_NAMES].to_numpy()).all(axis=1)
                    assigned=np.full(len(frame), -1, dtype=int)
                    assigned[finite]=ex.classify_generated(frame.loc[finite], prep["selection"]["selected"], centers, prep["clustering"])
                    matching=finite&(assigned==requested)
                    per_class_match=np.asarray([matching[requested==c].mean() for c in active])
                    info=dict(**metadata(row, before_sha), bank="C_fixed_raw_probe", pre_class_rejection=True,
                        draws_per_active_class=128, raw_inference_reused=False, raw_inference_reused_from=None)
                    frame=derived(frame.loc[finite])
                    bucket_rows, field_rows=class_and_bucket_statistics(frame, real, labels, quotas, info, reference_draws_per_class=128)
                    buckets.extend(bucket_rows);class_rows.extend(field_rows)
                    for field_row in field_rows:
                        c=field_row["cluster"]
                        field_row["class_matching_fraction"]=float(matching[requested==c].mean())
                        field_row["raw_finite_fraction"]=float(finite[requested==c].mean())
                    pm_all=next(r for r in bucket_rows if r["bucket"]=="all" and r["field"]=="PM25")
                    support, _=fidelity.support_audit(frame, train, scale, info)
                    summaries.append(dict(**info, raw_probe_rows=len(requested), finite_fraction=float(finite.mean()),
                        matching_fraction_class_balanced=float(matching.mean()),
                        matching_fraction_quota_weighted=float((quotas[active]/quotas.sum())@per_class_match),
                        covered_active_classes=int((per_class_match>0).sum()), active_classes=len(active),
                        minimum_class_matching_fraction=float(per_class_match.min()),
                        whole_active_class_coverage=bool((per_class_match>0).all()),
                        quota_weighted_pm_mean_shift=pm_all["quota_weighted_mean_shift"],
                        within_pm_std_ratio=pm_all["within_std_ratio"],
                        **support))
                    assert before_state==state_hash(g) and before_sha==fidelity.sha(path) and map_hash==state_hash(mapping)
                    assert all(module.training==mode for module, mode in modes)
                    mutation_checks.append(dict(fold=name, seed=seed, profile=profile, checkpoint_strategy=strategy,
                        epoch=int(row.checkpoint_epoch), checkpoint_sha256_unchanged=True, generator_state_unchanged=True,
                        mapping_state_unchanged=True, module_training_modes_unchanged=True))
                    seen[key]=strategy
                    inventory["checkpoint_aliases"].append(dict(profile=profile, strategy=strategy, epoch=int(row.checkpoint_epoch), computed=True))
                    del g
                    print(f"raw_C fold={name} seed={seed} profile={profile} strategy={strategy} epoch={int(row.checkpoint_epoch)} coverage={summaries[-1]['covered_active_classes']}/{len(active)}", flush=True)
            inventories.append(inventory)
    assert torch.equal(process_rng, torch.get_rng_state())
    tables={"raw_probe_summary.csv":summaries, "raw_probe_buckets.csv":buckets, "raw_probe_by_class_field.csv":class_rows}
    for filename, rows in tables.items():
        pd.DataFrame(rows).to_csv(destination/filename, index=False)
    fidelity.write_json(destination/"raw_probe_inventory_C.json", clean(inventories))
    fidelity.write_json(destination/"raw_probe_mutation_checks.json", clean(mutation_checks))
    baseline=pd.DataFrame(summaries)
    case=baseline[(baseline.fold=="main")&(baseline.seed==3407)&(baseline.profile=="baseline")&(baseline.checkpoint_strategy=="final")].iloc[0]
    previous=pd.read_csv(OLD/"train_only_fidelity"/"raw_failed_final_probe_summary.csv", float_precision="round_trip")
    reference=previous[(previous.fold=="main")&(previous.seed==3407)&(previous.physics_weight==.2)&(previous.checkpoint_strategy=="final")].iloc[0]
    for field in ["finite_fraction", "matching_fraction_class_balanced", "matching_fraction_quota_weighted", "covered_active_classes", "active_classes", "minimum_class_matching_fraction"]:
        assert case[field]==reference[field], (field, case[field], reference[field])
    fidelity.write_json(destination/"prior_bank_C_reproduction.json", dict(passed=True,
        fold="main", seed=3407, profile="baseline", epoch=100,
        covered_classes=int(case.covered_active_classes), active_classes=int(case.active_classes),
        quota_weighted_pm_mean_shift=float(case.quota_weighted_pm_mean_shift),
        coverage_and_match_fields_bit_exact=True, previous_source=str(OLD/"train_only_fidelity")))
    return len(summaries), len(mutation_checks), int(sum(r["raw_inference_reused"] for r in summaries))


def write_report(destination, accepted, raw, covariance):
    pm=accepted[accepted.field=="PM25"]
    relevant=["within_std_ratio", "quota_weighted_absolute_class_mean_shift"]
    grouped=pm.groupby(["fold", "profile", "checkpoint_strategy", "bucket"], sort=False)[relevant].agg(["mean", "count"])
    grouped.columns=["_".join(c) for c in grouped.columns]
    grouped.reset_index().to_csv(destination/"accepted_three_seed_pm_descriptive_summary.csv", index=False)
    raw_final=raw[raw.checkpoint_strategy=="final"]
    raw_group=raw_final.groupby(["fold", "profile"], sort=False)[["covered_active_classes", "matching_fraction_quota_weighted", "quota_weighted_pm_mean_shift", "within_pm_std_ratio"]].mean().reset_index()
    raw_group.to_csv(destination/"raw_final_three_seed_summary.csv", index=False)
    chemistry=covariance[(covariance.field=="RI_proxy")&(covariance.bucket=="all")]
    lines=["# 类别漂移与类内分布诊断（仅训练数据）", "",
        "本报告比较固定末轮 epoch 100 的嵌套损失消融，并单独保留训练 A 库选模后的结果。没有预测器拟合、验证或测试误差计算，也没有新的检查点筛选。", "",
        "接受后的样本受 AP 类别拒绝筛选影响；C 库在拒绝筛选前比较所有配置，同一折同一种子使用相同历史和噪声。末轮原始 C 库汇总如下：", "", raw_group.to_markdown(index=False, floatfmt=".4f"), "",
        "RI 可行性使用真实训练端点按各类最终配额重加权，分解整体协方差为类内项与类间项。Cauchy–Schwarz 上界允许改变类内交叉协方差，同时保持每类均值和标准差；上界仍小于零才表明 RI 正向约束与这些精确矩约束不相容。", "",
        chemistry[["fold", "real_quota_weighted_correlation", "real_within_covariance", "real_between_class_covariance", "exact_mean_std_covariance_upper_bound", "exact_means_std_requested_sign_impossible"]].to_markdown(index=False, floatfmt=".4f"), "",
        "Ni ≥ 10 与 Ni < 10 分开汇总，后者未参与新增类内矩损失。每个桶按原定配额重新归一；缺失任意请求类时，该桶整体均值漂移和宽度留空，避免把部分生成当作完整分布。", "",
        "类内宽度为配额加权人口方差的平方根。配额为 1 的接受集合必然方差为 0，因此同时提供同配额真实重采样的有限样本期望方差基线。低类内方差不单独构成模式坍塌证据，噪声增加也不自动说明分布更真实。", "",
        "NO₂、MDA8、RI、DI 的类均值漂移与类内标准差按类及桶保存。RI = NO₂ + MDA8 在 float64 中重算。MDA8 代理和全局协方差方向不代表完整化学动力学或质量守恒。", "",
        "训练最邻近距离、原始字段取值范围属于训练分布支持诊断；超出训练范围并不自动意味着物理不可能。这些诊断不能检验独立数据上的泛化。", ""]
    (destination/"类别一致性训练诊断报告.md").write_text("\n".join(lines), encoding="utf-8")


def self_check():
    fidelity.self_check()
    real=pd.DataFrame({"PM25":[0.,2.,10.,12.], "NO2":[0.,2.,0.,2.], "MDA8":[20.,20.,0.,0.], "DI":[0.,0.,1.,1.]})
    real["RI_proxy"]=real.NO2+real.MDA8
    summary, _=covariance_audit(real, np.array([0,0,1,1]), np.array([2,2]), {})
    ri=next(r for r in summary if r["bucket"]=="all" and r["field"]=="RI_proxy")
    assert ri["real_within_covariance"]==1. and ri["real_between_class_covariance"]==-50.
    assert ri["real_quota_weighted_covariance"]==-49. and ri["exact_mean_std_covariance_upper_bound"]==-49.
    assert ri["exact_means_std_requested_sign_impossible"]
    frame=real.copy();frame["requested_cluster"]=[0,0,1,1]
    buckets, _=class_and_bucket_statistics(frame, real, np.array([0,0,1,1]), np.array([2,2]), {})
    pm=next(r for r in buckets if r["bucket"]=="all" and r["field"]=="PM25")
    assert pm["within_std_ratio"]==1. and pm["quota_weighted_mean_shift"]==0.
    missing=frame.iloc[:2]
    buckets, _=class_and_bucket_statistics(missing, real, np.array([0,0,1,1]), np.array([2,2]), {})
    pm=next(r for r in buckets if r["bucket"]=="all" and r["field"]=="PM25")
    assert pm["within_std_ratio"] is None and pm["bucket_represented_quota_fraction"]==.5


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"outputs"/"class_consistency_20261013")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--primary-raw-only", action="store_true", help="Raw C probes only epoch100; accepted diagnostics remain all54.")
    parser.add_argument("--preflight", action="store_true", help="Read cutoff training schemas only; creates no formal diagnostics.")
    args=parser.parse_args();self_check()
    if args.self_check:
        print("Known covariance bound, missing-class, finite-quota and fidelity checks passed.", flush=True);return
    out=args.output.resolve()
    if args.preflight:
        names=[name for name in FOLDS if (out/f"fold_{name}"/"fold_preprocessing.json").exists()]
        for name in names:
            _, prep, train, _, ids, _, quotas, _=read_training_fold(out, name)
            print(f"preflight fold={name} train_end={prep['train_end']} rows={len(train)} eligible={len(ids)} quotas={quotas.sum()}", flush=True)
        return
    marker=out/"class_consistency_complete.json"
    if not marker.exists() or not fidelity.read_json(marker).get("completed"):
        raise RuntimeError("Complete frozen class-consistency training before formal diagnostic execution.")
    destination=out/"train_only_diagnostics";destination.mkdir(exist_ok=True)
    protocol=dict(primary="Fixed epoch100 nested loss comparisons", secondary="Existing training A-selected sets; no reselect",
        accepted_sets=54, profiles=PROFILES, folds=FOLDS, seeds=SEEDS,
        raw_scope="primary epoch100 only" if args.primary_raw_only else "final and available selected; same-epoch inference reused",
        bank="C_fixed_raw_probe", bank_draws_per_class=128, bank_private_seed_offset=27301,
        raw_shared_histories_noise="Within fold/seed across every profile/checkpoint; no class rejection",
        loader="Streaming CSV converts only training cutoff rows", fields=FIELDS,
        accepted_float_precision="Restore primitive float32 then derive WS/DI/RI in float64",
        buckets=BUCKETS, moment_min_real_count=10, variance_ddof=0,
        bucket_weights="Prescribed quotas renormalized inside bucket; missing classes leave aggregates null",
        covariance="Exact law of total covariance at quota-weighted real population",
        covariance_bounds="Between-class covariance +/- sum(quota_weight * std_PM_class * std_field_class); necessary only",
        all_risks="No independent validation inference; moment matching is univariate; full cross-covariance not constrained; MDA8 is an assumed proxy",
        no_training=True, no_predictor_fits=True, no_checkpoint_selection=True, validation_test_labels_scored=0,
        source_csv_sha256=fidelity.sha(ROOT/"data"/"supplied_data.csv"), script_sha256=fidelity.sha(Path(__file__)))
    path=destination/"diagnostic_protocol_before_analysis.json"
    if path.exists():
        assert fidelity.read_json(path)==protocol, "Diagnostic protocol changed; use new destination."
    else:fidelity.write_json(path, protocol)
    torch.set_num_threads(4)
    sources=source_rows(out)
    summaries, primitive_detail, buckets, classes, covariance, covariance_classes, inputs=[],[],[],[],[],[],[]
    for name in FOLDS:
        folder, prep, train, real, ids, labels, quotas, scale=read_training_fold(out, name)
        cov, covclasses=covariance_audit(real, labels, quotas, dict(fold=name, train_end=prep["train_end"]))
        covariance.extend(cov);covariance_classes.extend(covclasses)
        inputs.append(dict(fold=name, train_end=prep["train_end"], training_rows=len(train), eligible_rows=len(ids),
            maximum_converted_date=int(train.Date.max()), preprocessing_sha256=fidelity.sha(folder/"fold_preprocessing.json"),
            inventory_sha256=fidelity.sha(folder/"eligible_training_clusters.csv")))
        for row in sources[sources.fold==name].itertuples():
            path=Path(row.source_folder)/"synthetic.csv"
            epoch=finite_number(row.checkpoint_epoch)
            if epoch is None:
                assert not path.exists() and int(row.n_generated)==0
                frame=pd.DataFrame(columns=joint.PRIMITIVES+["requested_cluster"])
            else:
                frame=pd.read_csv(path, float_precision="round_trip")
                frame[joint.PRIMITIVES]=frame[joint.PRIMITIVES].astype(np.float32)
            frame=derived(frame)
            assert len(frame)==int(row.n_generated)
            info=metadata(row, fidelity.sha(path) if path.exists() else None)
            info["selected_checkpoint_available"]=epoch is not None
            summary, _=fidelity.diagnose(frame, real, labels, quotas, scale, info)
            support, details=fidelity.support_audit(frame, train, scale, info)
            assert summary["quota_complete"]==bool(row.quota_complete)
            summary.update(support);summaries.append(summary);primitive_detail.extend(details)
            bucket, detail=class_and_bucket_statistics(frame, real, labels, quotas, info)
            buckets.extend(bucket);classes.extend(detail)
    for filename, rows in [("accepted_fidelity_summary.csv", summaries), ("accepted_primitive_support.csv", primitive_detail),
        ("accepted_field_buckets.csv", buckets), ("accepted_by_class_field.csv", classes),
        ("real_quota_covariance_feasibility.csv", covariance), ("real_covariance_by_class.csv", covariance_classes)]:
        pd.DataFrame(rows).to_csv(destination/filename, index=False)
    fidelity.write_json(destination/"training_input_audit.json", inputs)
    n_raw, n_actual, n_alias=raw_bank_analysis(out, sources, destination, args.primary_raw_only)
    raw=pd.read_csv(destination/"raw_probe_summary.csv", float_precision="round_trip")
    write_report(destination, pd.DataFrame(buckets), raw, pd.DataFrame(covariance))
    fidelity.write_json(destination/"class_diagnostics_complete.json", dict(completed=True,
        accepted_sets=len(summaries), missing_or_partial_accepted_sets=sum(not r["quota_complete"] for r in summaries),
        raw_checkpoint_rows=n_raw, raw_actual_inferences=n_actual, raw_same_epoch_aliases=n_alias,
        expected_primary_raw_rows=27, raw_cpu_rng_unchanged=True, original_checkpoints_unchanged=True,
        generator_buffers_and_parameters_unchanged=True, mapping_buffers_unchanged=True,
        prior_failed_main_seed3407_bank_C_reproduced=True, new_gan_trainings=0, new_predictor_fits=0,
        validation_or_test_labels_scored=0, known_distribution_checks_passed=True))
    print(f"Train-only class diagnostics complete: accepted={len(summaries)} raw_rows={n_raw} raw_inferences={n_actual}.", flush=True)


if __name__=="__main__":main()
