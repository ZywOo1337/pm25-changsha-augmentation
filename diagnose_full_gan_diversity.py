"""CPU-only noise sensitivity for completed, frozen full-environment GAN runs.

This diagnostic fixes each real training history and regime, changing only the
noise. It neither trains nor uses validation/test labels. Low conditional noise
variation alone is not proof of mode collapse.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import full_environment_gan as joint
import run_experiment as ex
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
MAX_DRAWS = 32
NOISE_REPLICATES = 16


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_models(output, protocol):
    result = []
    for fold in protocol["folds"]:
        policies = protocol["main_policies"] if fold == "main" else protocol["historical_policies"]
        for seed in protocol["seeds"]:
            for policy in policies:
                for role in ["no_covariance", "covariance"]:
                    path = output/f"fold_{fold}"/f"seed_{seed}"/policy/role/"model.pt"
                    if not path.is_file():
                        raise FileNotFoundError(f"Completed run is missing a frozen checkpoint: {path}")
                    result.append((fold, seed, policy, role, path))
    return result


def prepare_training(source, folder):
    frozen = read_json(folder/"fold_preprocessing.json")
    # Slice before engineering and retain only this fold's training period.
    train = ex.engineer(source[(source.date >= pd.Timestamp(frozen["train_start"])) &
                               (source.date <= pd.Timestamp(frozen["train_end"]))]
                        .sort_values("date").reset_index(drop=True))
    if len(train) != frozen["n_train"]:
        raise ValueError(f"Training row count differs from frozen preprocessing: {folder}")
    if frozen["primitives"] != joint.PRIMITIVES or frozen["predictors"] != joint.PREDICTORS:
        raise ValueError(f"Frozen environmental column order differs from implementation: {folder}")
    eligible = pd.read_csv(folder/"eligible_training_clusters.csv", parse_dates=["date"])
    ids = eligible.endpoint_id.to_numpy(dtype=int)
    labels = eligible.cluster.to_numpy(dtype=int)
    if len(ids) != frozen["n_eligible"] or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Invalid eligible endpoint inventory: {folder}")
    if len(ids) == 0 or (ids < 0).any() or (ids >= len(train)).any():
        raise ValueError(f"Training endpoint IDs are unavailable: {folder}")
    if not np.array_equal(train.date.iloc[ids].to_numpy(), eligible.date.to_numpy()):
        raise ValueError(f"Training endpoint dates do not match the frozen inventory: {folder}")
    minimum = np.asarray(frozen["full_minimum"], dtype=np.float64)
    span = np.asarray(frozen["full_span"], dtype=np.float64)
    if minimum.shape != (len(joint.FULL_NAMES),) or span.shape != minimum.shape or not (span > 0).all():
        raise ValueError(f"Invalid frozen environmental scaling: {folder}")
    actual = train[joint.FULL_NAMES].to_numpy(dtype=np.float64)
    if not np.isfinite(actual).all():
        raise ValueError(f"Nonfinite training values: {folder}")
    # Verify saved scaling and peak rather than silently fitting a replacement.
    np.testing.assert_allclose(minimum, actual.min(0), rtol=0., atol=1e-9)
    np.testing.assert_allclose(span, np.maximum(actual.max(0)-actual.min(0), 1e-8), rtol=0., atol=1e-9)
    if float(train.PM25.max()) != frozen["maximum"]:
        raise ValueError(f"Frozen PM maximum disagrees with training values: {folder}")
    normalized = ((actual-minimum)/span).astype(np.float32)
    return frozen, train, ids, labels, normalized, actual[ids].std(axis=0, ddof=0)


def diagnose_model(output, fold, seed, policy, role, path, training):
    frozen, train, ids, labels, normalized, train_std = training
    saved = torch.load(path, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    if saved["primitive_names"] != joint.PRIMITIVES:
        raise ValueError(f"Checkpoint primitive order differs: {path}")
    if cfg["pm_maximum"] != frozen["maximum"] or cfg["pm_minimum"] != frozen["full_minimum"][0] or cfg["pm_span"] != frozen["full_span"][0]:
        raise ValueError(f"Checkpoint peak/scaling differs from frozen fold: {path}")
    probabilities = np.asarray(cfg["gan_class_probabilities"], dtype=np.float64)
    quota = read_json(path.parents[3]/f"quota_{policy}.json")
    expected = np.asarray(quota["quotas"], dtype=np.float64)/quota["total"]
    np.testing.assert_allclose(probabilities, expected, rtol=0., atol=1e-12)
    weights = ex.generator_sampling_weights(labels, probabilities)
    weights /= weights.sum()
    n_draws = min(MAX_DRAWS, len(ids))
    # Sampling with replacement preserves the frozen per-row quota mass; the
    # table separately records how many distinct endpoints were drawn.
    rng = np.random.default_rng(seed+39071)
    chosen = rng.choice(len(ids), size=n_draws, replace=True, p=weights)
    endpoint_ids = ids[chosen]
    length = cfg["window"]
    if (endpoint_ids < length).any():
        raise ValueError(f"Eligible endpoint lacks a complete historical window: {path}")
    context = torch.tensor(np.stack([normalized[t-length:t, :len(joint.PRIMITIVES)]
                                     for t in endpoint_ids]), dtype=torch.float32)
    classes = torch.tensor(labels[chosen], dtype=torch.long)
    means = saved["generator"]["class_means"].detach().cpu().numpy()
    generator = joint.BoundedGenerator(len(joint.PRIMITIVES), cfg, means)
    generator.load_state_dict(saved["generator"])
    generator.eval()
    mapping = joint.FullEnvironmentalMap(frozen["full_minimum"], frozen["full_span"], frozen["maximum"])
    # This also verifies saved tensors against the frozen preprocessing.
    for key, value in mapping.state_dict().items():
        torch.testing.assert_close(value, saved["mapping"][key], rtol=0., atol=0.)
    mapping.load_state_dict(saved["mapping"])
    torch.manual_seed(seed+39071)
    noise = torch.randn(n_draws*NOISE_REPLICATES, cfg["noise_dim"])
    with torch.inference_mode():
        _, raw = mapping(generator(context.repeat_interleave(NOISE_REPLICATES, dim=0),
                                   noise, classes.repeat_interleave(NOISE_REPLICATES)))
    values = raw.numpy().astype(np.float64).reshape(n_draws, NOISE_REPLICATES, len(joint.FULL_NAMES))
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite fixed-history noise responses: {path}")
    if train_std[0] <= 0:
        raise ValueError(f"Training PM standard deviation is zero: {path}")
    noise_std = values.std(axis=1, ddof=0)
    standardized = np.divide(noise_std, train_std[None, :],
                             out=np.full_like(noise_std, np.nan), where=train_std[None, :] > 0)
    identifiers = dict(fold=fold, seed=seed, policy=policy, role=role)
    summary = dict(**identifiers, checkpoint=str(path.relative_to(output)),
        n_draws=n_draws, n_unique_endpoints=len(np.unique(endpoint_ids)), n_noises=NOISE_REPLICATES,
        mean_pm_noise_std=float(noise_std[:, 0].mean()), median_pm_noise_std=float(np.median(noise_std[:, 0])),
        training_pm_std=float(train_std[0]), mean_pm_noise_std_ratio=float(standardized[:, 0].mean()),
        median_pm_noise_std_ratio=float(np.median(standardized[:, 0])),
        mean_environment_standardized_noise_std=float(np.nanmean(standardized[:, 1:])),
        median_environment_standardized_noise_std=float(np.nanmedian(standardized[:, 1:])),
        constant_training_environment_features=int((train_std[1:] == 0).sum()),
        peak_exceedance_rate=float((values[:, :, 0] > frozen["maximum"]).mean()))
    endpoints = [dict(**identifiers, draw=draw, endpoint_id=int(endpoint),
        date=str(train.date.iloc[endpoint].date()), cluster=int(labels[chosen[draw]]),
        pm_noise_std=float(noise_std[draw, 0]), pm_noise_std_ratio=float(standardized[draw, 0]),
        pm_noise_mean=float(values[draw, :, 0].mean()), pm_noise_min=float(values[draw, :, 0].min()),
        pm_noise_max=float(values[draw, :, 0].max())) for draw, endpoint in enumerate(endpoint_ids)]
    features = [dict(**identifiers, feature=name, training_std=float(train_std[i]),
        mean_noise_std=float(noise_std[:, i].mean()), median_noise_std=float(np.median(noise_std[:, i])),
        mean_standardized_noise_std=float(np.nanmean(standardized[:, i])) if train_std[i] > 0 else None)
        for i, name in enumerate(joint.FULL_NAMES)]
    return summary, endpoints, features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True,
                        help="Existing completed full-environment GAN experiment directory")
    parser.add_argument("--source", type=Path, default=ROOT/"data"/"supplied_data.csv")
    args = parser.parse_args()
    output = args.output.resolve()
    completed_path = output/"full_environment_complete.json"
    if not completed_path.is_file() or not read_json(completed_path).get("completed", False):
        raise RuntimeError("Full-environment experiment is incomplete; wait for full_environment_complete.json.")
    protocol = read_json(output/"protocol_before_training.json")["protocol"]
    if sha256(args.source) != protocol["source_csv_sha256"]:
        raise ValueError("The supplied data CSV differs from the experiment's frozen source SHA256.")
    for name in ["full_environment_gan.py", "run_experiment.py"]:
        if sha256(ROOT/name) != sha256(output/"code_snapshot"/name):
            raise ValueError(f"Inference implementation has changed since training: {name}; restore the frozen implementation before diagnosis.")
    models = expected_models(output, protocol)
    if len(models) != read_json(completed_path)["expected_gans"]:
        raise ValueError("Frozen checkpoint count disagrees with experiment completion inventory.")
    report_dir = output/"noise_diversity_diagnostic"
    if report_dir.exists():
        raise FileExistsError(f"Preserve existing noise diagnostic; directory already exists: {report_dir}")
    torch.set_num_threads(4)
    source = pd.read_csv(args.source, float_precision="round_trip")
    source["date"] = pd.to_datetime(source.Date.astype(str), format="%Y%m%d")
    cache, summaries, endpoints, features = {}, [], [], []
    for fold, seed, policy, role, path in models:
        if fold not in cache:
            cache[fold] = prepare_training(source, output/f"fold_{fold}")
        summary, sample_rows, feature_rows = diagnose_model(output, fold, seed, policy, role, path, cache[fold])
        summaries.append(summary); endpoints.extend(sample_rows); features.extend(feature_rows)
        print(f"{fold} seed={seed} {policy} {role}: PM noise std={summary['mean_pm_noise_std']:.6f}, ratio={summary['mean_pm_noise_std_ratio']:.6f}", flush=True)
    report_dir.mkdir()
    pd.DataFrame(summaries).to_csv(report_dir/"checkpoint_noise_sensitivity.csv", index=False)
    pd.DataFrame(endpoints).to_csv(report_dir/"endpoint_noise_sensitivity.csv", index=False)
    pd.DataFrame(features).to_csv(report_dir/"feature_noise_sensitivity.csv", index=False)
    lines = ["# 全环境 GAN 的固定历史噪声敏感度诊断", "",
        f"逐个重建 {len(models)} 个冻结 checkpoint，仅在 CPU 推理，未训练或使用验证／测试标签。",
        "每个模型按其冻结的类别配额概率，以 q_i/N_i 为训练终点抽样权重，最多抽取 32 个位置（有放回，可能重复）。每个位置的历史与类别保持相同，输入 16 组独立标准正态噪声；关闭 dropout。相同种子和配额的两软损失分支使用相同抽样及噪声。",
        "PM 标准差在物理浓度单位下计算，比例的分母为该折连续历史可用训练终点的真实 PM 总体标准差（ddof=0）。环境变异按各环境量自身的训练标准差定标；常数特征不进入比例汇总。",
        "", "|时间折|配额|分支|种子|不同终点数/抽样位置|PM 噪声标准差均值|PM 噪声标准差中位数|相对训练 PM 标准差|环境定标变异均值|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"|{row['fold']}|{row['policy']}|{row['role']}|{row['seed']}|{row['n_unique_endpoints']}/{row['n_draws']}|{row['mean_pm_noise_std']:.6f}|{row['median_pm_noise_std']:.6f}|{row['mean_pm_noise_std_ratio']:.6f}|{row['mean_environment_standardized_noise_std']:.6f}|")
    lines.extend(["", "固定历史下的低噪声变异不自动证明 mode collapse：模型仍可能随历史或类别变化，而且本诊断没有估计真实条件分布的应有方差。它有助检查监督重构、类别均值锚点或其他损失是否让模型忽略噪声。判定是否需要减弱重构损失，还应结合预测效果、跨历史样本的多样性及真实分布覆盖，不能只追求噪声变异变大。",
        "共同峰值上界和定义恒等式仍作用于全部输出；该诊断未经生成后的类别拒绝筛选，用于观察生成器本身对噪声的响应。有限抽样只提供诊断，不是新的独立验证。",
        "", "详细记录：checkpoint_noise_sensitivity.csv、endpoint_noise_sensitivity.csv、feature_noise_sensitivity.csv。"])
    (report_dir/"固定历史噪声敏感度报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    ex.dump_json(report_dir/"noise_diagnostic_complete.json", dict(completed=True, checkpoints=len(models),
        maximum_draws_per_model=MAX_DRAWS, noise_replicates=NOISE_REPLICATES,
        cpu_only=True, trained_models=0, used_validation_or_test_labels=False,
        source_sha256=sha256(args.source), checkpoint_sha256={str(path.relative_to(output)):sha256(path) for *_, path in models}))


if __name__ == "__main__":
    main()
