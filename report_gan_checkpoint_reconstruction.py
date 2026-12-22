"""Report the completed reconstruction/checkpoint study without fitting models.

Training bank A chooses a checkpoint; independent-noise bank B only audits it.
Per-class generation logs, checkpoint metadata, failures and missing seeds stay
visible. Core inverse-quota comparisons and capped-quota rescue are separate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Load the established sklearn/OpenMP runtime before importing torch on this
# Anaconda host; do not use the unsafe duplicate-runtime environment override.
import run_experiment as ex
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch

ROOT = Path(__file__).resolve().parent
FOLDS = ["main", "historical_2020", "historical_2021"]
KINDS = ["rf", "hgb", "svr"]
QKEYS = ["fold", "seed", "policy", "reconstruction_weight", "checkpoint_strategy"]
ARMS = [(10., "final"), (10., "training_selected"), (2., "final"), (2., "training_selected")]
ARM_NAMES = ["R=10，末轮", "R=10，训练选择", "R=2，末轮", "R=2，训练选择"]
COLORS = ["#8091AA", "#354C73", "#D5B079", "#B57A30"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def as_bool(values):
    return values.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def num(value, digits=3):
    return f"{float(value):.{digits}f}" if pd.notna(value) and np.isfinite(float(value)) else "缺失"


def flag(value):
    return "通过" if bool(value) else "失败"


def profile_folder(out, row):
    return out / f"fold_{row['fold']}" / f"seed_{int(row['seed'])}" / row["policy"] / f"recon_{row['reconstruction_weight']:g}"


def audit_quotas(out, quality):
    """Match expected, logged and actual per-class accepted rows; never repair."""
    records = []
    for row in quality.to_dict("records"):
        quota = read_json(out / f"fold_{row['fold']}" / f"quota_{row['policy']}.json")
        expected = np.asarray(quota["quotas"], dtype=int)
        folder = profile_folder(out, row) / row["checkpoint_strategy"]
        path = folder / "quota_completion.csv"
        accepted = np.zeros(len(expected), dtype=int)
        requested = np.zeros(len(expected), dtype=int)
        log_ok = False
        actual_ok = False
        n_actual, attempts, nonfinite = 0, 0, 0
        failed_classes = np.flatnonzero(expected).tolist()
        if path.exists():
            log = pd.read_csv(path)
            clusters = log.cluster.to_numpy(dtype=int)
            valid = len(set(clusters)) == len(clusters) and bool(((clusters >= 0) & (clusters < len(expected))).all())
            if valid:
                accepted[clusters] = log.accepted.to_numpy(dtype=int)
                requested[clusters] = log.requested.to_numpy(dtype=int)
                log_ok = bool(np.array_equal(requested, expected) and np.array_equal(accepted, expected))
                failed_classes = np.flatnonzero((accepted != expected) | (requested != expected)).tolist()
            attempts = int(log.attempted.sum())
            nonfinite = int(log.nonfinite_candidates.sum())
            source = pd.read_csv(folder / "synthetic.csv", float_precision="round_trip")
            n_actual = len(source)
            raw_counts = np.zeros(len(expected), dtype=int)
            if n_actual:
                classes = source.requested_cluster.to_numpy(dtype=int)
                if ((classes >= 0) & (classes < len(expected))).all():
                    raw_counts = np.bincount(classes, minlength=len(expected))
                actual_ok = bool(np.array_equal(raw_counts, accepted) and
                                 (source.requested_cluster == source.assigned_cluster).all())
            else:
                actual_ok = bool(np.array_equal(raw_counts, accepted))
            actual_ok = actual_ok and n_actual == int(row["n_generated"])
        row.update(quota_log_exists=path.exists(), quota_log_matches=log_ok,
                   actual_rows_match_quota_log=actual_ok,
                   quota_audit_passed=bool(log_ok and actual_ok),
                   quota_requested_total=int(expected.sum()), quota_accepted_total=int(accepted.sum()),
                   quota_acceptance_fraction=float(accepted.sum() / max(expected.sum(), 1)),
                   actual_synthetic_rows=n_actual, candidate_attempts=attempts,
                   nonfinite_candidates=nonfinite, failed_class_ids=json.dumps(failed_classes),
                   final_usable=bool(row["passed"] and row["quota_complete"] and log_ok and actual_ok))
        records.append(row)
    return pd.DataFrame(records)


def audit_checkpoints(out, quality, protocol):
    records, probe_records, metadata_records = [], [], []
    profiles = quality.drop_duplicates(["fold", "seed", "policy", "reconstruction_weight"])
    for row in profiles.to_dict("records"):
        folder = profile_folder(out, row)
        choice = read_json(folder / "checkpoint_choice.json")
        a = read_json(folder / "probe_A_scores.json")
        b = read_json(folder / "probe_B_audit.json")
        eligible = [r for r in a if r.get("qualified") and r.get("score") is not None and np.isfinite(r["score"])]
        recomputed = min(eligible, key=lambda r: (r["score"], r["epoch"]))["epoch"] if eligible else None
        selected = choice["selected_epoch"]
        if choice.get("selection_uses_bank") != "A" or not choice.get("audit_bank_B_does_not_reselect"):
            raise RuntimeError(f"Invalid A-only selection declaration: {folder}")
        if selected != recomputed:
            raise RuntimeError(f"Saved checkpoint choice disagrees with A-only rule: {folder}")
        profile_rows = quality[(quality.fold == row["fold"]) & (quality.seed == row["seed"])
                               & (quality.policy == row["policy"]) & np.isclose(quality.reconstruction_weight, row["reconstruction_weight"])]
        for outcome in profile_rows.to_dict("records"):
            expected_epoch = 100 if outcome["checkpoint_strategy"] == "final" else selected
            if expected_epoch is None:
                if pd.notna(outcome["checkpoint_epoch"]) or outcome["selected_checkpoint_available"] or outcome["n_generated"] != 0:
                    raise RuntimeError(f"Unqualified checkpoint silently received an output/fallback: {folder}")
            elif outcome["checkpoint_epoch"] != expected_epoch or not outcome["selected_checkpoint_available"]:
                raise RuntimeError(f"Accepted-set epoch differs from frozen checkpoint choice: {folder}")
        by_a = {r["epoch"]: r for r in a}
        by_b = {r["epoch"]: r for r in b}
        quota = read_json(out / f"fold_{row['fold']}" / f"quota_{row['policy']}.json")
        expected_quota = np.asarray(quota["quotas"], dtype=float)
        prep = read_json(out / f"fold_{row['fold']}" / "fold_preprocessing.json")
        for bank, values in [("A", a), ("B", b)]:
            inventory = read_json(folder / f"probe_inventory_{bank}.json")
            if (inventory["bank"] != bank or sorted(inventory["active_classes"]) != np.flatnonzero(expected_quota).tolist()
                    or inventory["maximum_endpoint_id"] >= prep["n_train"]
                    or inventory["probe_rows"] != len(inventory["active_classes"]) * (256 if bank == "A" else 128)):
                raise RuntimeError(f"Probe inventory bank mismatch: {folder}")
            for r in values:
                probe_records.append({k: row[k] for k in ["fold", "seed", "policy", "reconstruction_weight"]} | r)
        metadata_ok = True
        for epoch in protocol["checkpoint_epochs"]:
            saved = torch.load(folder / "checkpoints" / f"epoch_{epoch:03d}.pt", map_location="cpu", weights_only=True)
            cfg = saved["config"]
            good = bool(saved["epoch"] == epoch and np.isclose(cfg["reconstruction_weight"], row["reconstruction_weight"])
                        and np.isclose(cfg["physics_weight"], protocol["physics_weight"])
                        and np.isclose(cfg["moment_weight"], protocol["moment_weight"])
                        and np.isclose(cfg["pm_maximum"], prep["maximum"])
                        and np.allclose(cfg["gan_class_probabilities"], expected_quota / expected_quota.sum())
                        and "pm_upper" in saved["generator"]
                        and 0 < float(saved["generator"]["pm_upper"]) <= cfg["pm_maximum"])
            metadata_records.append({k: row[k] for k in ["fold", "seed", "policy", "reconstruction_weight"]} |
                                    dict(epoch=epoch, metadata_passed=good, physics_weight=cfg["physics_weight"],
                                         moment_weight=cfg["moment_weight"], reconstruction_weight_saved=cfg["reconstruction_weight"],
                                         hard_peak_buffer=float(saved["generator"]["pm_upper"]),
                                         training_maximum=cfg["pm_maximum"]))
            metadata_ok = metadata_ok and good
            del saved
        if not metadata_ok:
            raise RuntimeError(f"Checkpoint configuration metadata differs from fixed protocol: {folder}")
        record = {k: row[k] for k in ["fold", "seed", "policy", "reconstruction_weight"]}
        record.update(selected_epoch=selected, qualified_checkpoint_exists=selected is not None,
                      selector_recomputed_matches=True, checkpoint_metadata_passed=metadata_ok,
                      n_A_qualified=len(eligible), n_B_qualified=sum(bool(r.get("qualified")) for r in b),
                      selected_A_qualified=False if selected is None else bool(by_a[selected]["qualified"]),
                      selected_B_qualified=False if selected is None else bool(by_b[selected]["qualified"]),
                      final_A_qualified=bool(by_a[100]["qualified"]), final_B_qualified=bool(by_b[100]["qualified"]),
                      selected_A_score=None if selected is None else by_a[selected].get("score"),
                      selected_B_score=None if selected is None else by_b[selected].get("score"),
                      final_A_score=by_a[100].get("score"), final_B_score=by_b[100].get("score"))
        records.append(record)
    return pd.DataFrame(records), pd.DataFrame(probe_records), pd.DataFrame(metadata_records)


def paired_metrics(metrics, quality, dimension):
    gan = metrics[metrics.role == "covariance_gan"].copy()
    if dimension == "checkpoint":
        keys = ["fold", "seed", "policy", "reconstruction_weight", "kind"]
        before, after = gan[gan.checkpoint_strategy == "final"], gan[gan.checkpoint_strategy == "training_selected"]
    else:
        keys = ["fold", "seed", "policy", "checkpoint_strategy", "kind"]
        before, after = gan[np.isclose(gan.reconstruction_weight, 10.)], gan[np.isclose(gan.reconstruction_weight, 2.)]
    pairs = after.merge(before, on=keys, suffixes=("_after", "_before"), validate="one_to_one")
    result = pairs[keys].copy()
    for metric in ["rmse_all", "rmse_pollution", "score"]:
        result[f"{metric}_before"] = pairs[f"{metric}_before"]
        result[f"{metric}_after"] = pairs[f"{metric}_after"]
        result[f"delta_{metric}"] = pairs[f"{metric}_after"] - pairs[f"{metric}_before"]
    for name, arm in [("before", before), ("after", after)]:
        check = arm[QKEYS + ["kind"]].merge(quality[QKEYS + ["final_usable"]], on=QKEYS, validate="many_to_one")
        check = check[keys + ["final_usable"]].rename(columns={"final_usable": f"{name}_quality_passed"})
        result = result.merge(check, on=keys, how="left", validate="one_to_one")
    result["both_final_quality_passed"] = result.before_quality_passed & result.after_quality_passed
    return result


def paired_quality(quality):
    keys = ["fold", "seed", "policy", "reconstruction_weight"]
    before = quality[quality.checkpoint_strategy == "final"]
    after = quality[quality.checkpoint_strategy == "training_selected"]
    pairs = after.merge(before, on=keys, suffixes=("_selected", "_final"), validate="one_to_one")
    columns = keys + [f"{x}_{suffix}" for x in ["checkpoint_epoch", "passed", "quota_audit_passed", "final_usable", "quota_accepted_total"]
                      for suffix in ["final", "selected"]]
    result = pairs[columns].copy()
    for key in ["quota_acceptance_fraction", "corr_pm_di", "corr_pm_ri_proxy", "peak_exceedance_rate"]:
        result[f"{key}_final"] = pairs[f"{key}_final"] if f"{key}_final" in pairs else np.nan
        result[f"{key}_selected"] = pairs[f"{key}_selected"] if f"{key}_selected" in pairs else np.nan
        result[f"delta_{key}"] = result[f"{key}_selected"] - result[f"{key}_final"]
    return result


def assess_candidates(metrics, quality, seeds):
    records = []
    for (fold, policy, recon, strategy), q in quality.groupby(["fold", "policy", "reconstruction_weight", "checkpoint_strategy"]):
        for kind in KINDS:
            g = metrics[(metrics.role == "covariance_gan") & (metrics.fold == fold) & (metrics.policy == policy)
                        & np.isclose(metrics.reconstruction_weight, recon) & (metrics.checkpoint_strategy == strategy) & (metrics.kind == kind)]
            all_seeds = sorted(g.seed.astype(int).tolist()) == sorted(seeds)
            all_quality = sorted(q.seed.astype(int).tolist()) == sorted(seeds) and bool(q.final_usable.all())
            guard = all_seeds and bool(g.prediction_guard.all())
            score = float(g.score.mean()) if len(g) else None
            records.append(dict(fold=fold, policy=policy, reconstruction_weight=recon, checkpoint_strategy=strategy,
                                kind=kind, n_prediction_seeds=len(g), all_seeds_present=all_seeds,
                                all_final_physics_and_quota_passed=all_quality, all_prediction_guards=guard,
                                mean_score=score, controlled_candidate=bool(all_seeds and all_quality and guard and score < 1)))
    return pd.DataFrame(records)


def summary_metrics(metrics, quality):
    result = metrics.groupby(["fold", "policy", "role", "reconstruction_weight", "checkpoint_strategy", "kind"]).agg(
        n_seeds=("seed", "nunique"), rmse_all_mean=("rmse_all", "mean"), rmse_all_std=("rmse_all", "std"),
        rmse_pollution_mean=("rmse_pollution", "mean"), rmse_pollution_std=("rmse_pollution", "std"),
        mean_score=("score", "mean"), prediction_guard_all=("prediction_guard", "all")).reset_index()
    baselines = metrics[metrics.role == "no_augmentation"][["fold", "seed", "kind", "rmse_all", "rmse_pollution"]]
    generated = metrics[metrics.role == "covariance_gan"].merge(baselines, on=["fold", "seed", "kind"], suffixes=("", "_baseline"), validate="many_to_one")
    generated["delta_rmse_all"] = generated.rmse_all - generated.rmse_all_baseline
    generated["delta_rmse_pollution"] = generated.rmse_pollution - generated.rmse_pollution_baseline
    generated = generated.merge(quality[QKEYS + ["final_usable"]], on=QKEYS, validate="many_to_one")
    return result, generated


def configure_plotting():
    fonts = {x.name for x in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family": next((x for x in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"] if x in fonts), "DejaVu Sans"),
                         "axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 170})


def make_figures(out, relative, quality, probes, checkpoints, seeds):
    (out / "figures").mkdir(exist_ok=True)
    paths = []
    figure, axes = plt.subplots(3, 2, figsize=(11, 10), squeeze=False)
    for row, fold in enumerate(FOLDS):
        for col, metric in enumerate(["delta_rmse_all", "delta_rmse_pollution"]):
            axis = axes[row, col]
            for arm, ((recon, strategy), name, color) in enumerate(zip(ARMS, ARM_NAMES, COLORS)):
                values = relative[(relative.fold == fold) & (relative.policy == "patent_inverse") & np.isclose(relative.reconstruction_weight, recon)
                                  & (relative.checkpoint_strategy == strategy)]
                positions = np.arange(3) + (arm - 1.5) * .18
                means = []
                for kind in KINDS:
                    g = values[values.kind == kind]
                    means.append(g[metric].mean() if sorted(g.seed.astype(int)) == sorted(seeds) else np.nan)
                axis.bar(positions, means, .17, color=color, label=name)
            axis.axhline(0, lw=.8, color="#333333")
            axis.set_xticks(np.arange(3), [x.upper() for x in KINDS])
            axis.set_title(f"{fold}：{'整体' if col == 0 else '污染日'}")
            axis.set_ylabel("相对不扩充的 RMSE 差（μg/m³）")
            axis.grid(axis="y", alpha=.2); axis.set_axisbelow(True)
    figure.suptitle("固定逆频数配额：2×2 生成器优化诊断", y=.995, fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=4, frameon=False)
    figure.text(.5, .012, "仅绘制三个种子都有预测结果的均值；缺失不补值。负值为改善；物理或配额失败另表保留。", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, .91))
    path = out / "figures" / "core_paired_rmse.png"; figure.savefig(path); plt.close(figure); paths.append(path)
    figure, axes = plt.subplots(3, 2, figsize=(10, 9), squeeze=False)
    for row, fold in enumerate(FOLDS):
        for col, field in enumerate(["quota_audit_passed", "final_usable"]):
            axis = axes[row, col]
            for i, (strategy, color, name) in enumerate([("final", COLORS[0], "末轮"), ("training_selected", COLORS[1], "训练选择")]):
                g = quality[(quality.fold == fold) & (quality.policy == "patent_inverse") & (quality.checkpoint_strategy == strategy)]
                counts = [int(g[np.isclose(g.reconstruction_weight, r)][field].sum()) for r in [10., 2.]]
                axis.bar(np.arange(2) + (i - .5) * .3, counts, .28, label=name, color=color)
            axis.set_xticks([0, 1], ["R=10", "R=2"]); axis.set_yticks(range(len(seeds) + 1))
            axis.set_ylim(0, len(seeds) + .4); axis.set_ylabel("通过的种子数 / 3")
            axis.set_title(f"{fold}：{'逐类配额核验' if col == 0 else '最终物理与配额同时通过'}")
            axis.grid(axis="y", alpha=.2); axis.set_axisbelow(True)
    figure.suptitle("最终实际生成集的验收；训练探针覆盖不能代替配额", y=.995, fontsize=13)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, .90))
    path = out / "figures" / "final_quality_and_quota.png"; figure.savefig(path); plt.close(figure); paths.append(path)
    figure, axes = plt.subplots(3, 2, figsize=(10, 9), squeeze=False)
    for row, seed in enumerate(seeds):
        for col, recon in enumerate([10., 2.]):
            axis = axes[row, col]
            for bank, color in [("A", "#354C73"), ("B", "#B57A30")]:
                g = probes[(probes.fold == "main") & (probes.policy == "patent_inverse") & (probes.seed == seed)
                           & np.isclose(probes.reconstruction_weight, recon) & (probes.bank == bank)].sort_values("epoch")
                axis.plot(g.epoch, g.score, color=color, alpha=.6, lw=1, label=f"探针 {bank}")
                for good, marker in [(True, "o"), (False, "x")]:
                    z = g[g.qualified == good]; axis.scatter(z.epoch, z.score, color=color, marker=marker, s=30)
            chosen = checkpoints[(checkpoints.fold == "main") & (checkpoints.policy == "patent_inverse") & (checkpoints.seed == seed)
                                 & np.isclose(checkpoints.reconstruction_weight, recon)].selected_epoch.iloc[0]
            if pd.notna(chosen):
                axis.axvline(chosen, ls="--", color="#808080", lw=.8)
            axis.set_title(f"种子 {seed}；R={recon:g}；选择轮次 {int(chosen) if pd.notna(chosen) else '无'}")
            axis.set_xticks([40, 60, 80, 100]); axis.set_ylabel("固定重构 + 5×矩分数（越低越好）")
            axis.grid(alpha=.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle("主验证训练探针：圆点合格，叉号不合格", y=.995, fontsize=14)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .955), ncol=2, frameon=False)
    figure.text(.5, .012, "A 在合格检查点中选择；B 使用独立噪声作审计，不重新选择。两者历史均属于训练数据。", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, .90))
    path = out / "figures" / "main_training_probe_audit.png"; figure.savefig(path); plt.close(figure); paths.append(path)
    return paths


def table_metrics(lines, summary, fold, policy):
    panel = summary[(summary.fold == fold) & ((summary.policy == policy) | (summary.role == "no_augmentation"))]
    lines += ["", "|模型|角色|重构权重|检查点|整体 RMSE|污染日 RMSE|实际种子数|", "|---|---|---:|---|---:|---:|---:|"]
    for kind in KINDS:
        for r in panel[panel.kind == kind].itertuples():
            role = {"no_augmentation": "不扩充", "bootstrap": "真实重采样", "covariance_gan": "GAN"}[r.role]
            recon = "—" if r.reconstruction_weight < 0 else f"{r.reconstruction_weight:g}"
            strategy = {"final": "末轮", "training_selected": "训练选择", "none": "—"}[r.checkpoint_strategy]
            lines.append(f"|{kind.upper()}|{role}|{recon}|{strategy}|{num(r.rmse_all_mean)}|{num(r.rmse_pollution_mean)}|{r.n_seeds}|")


def append_pair_table(lines, pairs, dimension):
    grouping = ["fold", "policy", "reconstruction_weight" if dimension == "checkpoint" else "checkpoint_strategy", "kind"]
    lines += ["", "|折|配额|固定条件|模型|实际配对数|两臂均通过最终验收数|整体 RMSE 差均值|污染日 RMSE 差均值|", "|---|---|---|---|---:|---:|---:|---:|"]
    for keys, g in pairs.groupby(grouping):
        fold, policy, fixed, kind = keys
        lines.append(f"|{fold}|{policy}|{fixed}|{kind.upper()}|{len(g)}|{int(g.both_final_quality_passed.sum())}|{num(g.delta_rmse_all.mean())}|{num(g.delta_rmse_pollution.mean())}|")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "gan_checkpoint_reconstruction_20261013")
    args = p.parse_args(); out = args.output.resolve()
    marker = out / "checkpoint_reconstruction_complete.json"
    if not marker.exists() or not read_json(marker).get("completed"):
        raise RuntimeError("Training completion marker is absent; final reporting is forbidden.")
    complete = read_json(marker); protocol = read_json(out / "protocol_before_training.json")["protocol"]
    seeds = protocol["seeds"]
    metrics = pd.read_csv(out / "validation_metrics.csv", float_precision="round_trip")
    quality = pd.read_csv(out / "accepted_quality.csv", float_precision="round_trip")
    metrics["prediction_guard"] = as_bool(metrics.prediction_guard)
    for key in ["passed", "quota_complete", "finite", "selected_checkpoint_available", "domain_passed"]:
        quality[key] = as_bool(quality[key]) if key in quality else False
    if metrics.duplicated(QKEYS + ["role", "kind"]).any() or quality.duplicated(QKEYS).any():
        raise RuntimeError("Duplicate experiment arms found.")
    expected = {(fold, seed, policy, recon, strategy) for fold in FOLDS for seed in seeds
                for policy, recon in ([("patent_inverse", 10.), ("patent_inverse", 2.)] + ([("capped_inverse", 10.)] if fold == "main" else []))
                for strategy in ["final", "training_selected"]}
    actual = {tuple(r[k] for k in QKEYS) for r in quality.to_dict("records")}
    if actual != expected:
        raise RuntimeError(f"Missing/extra generated-set outcomes: missing={expected-actual}, extra={actual-expected}")
    quality = audit_quotas(out, quality)
    checkpoints, probes, metadata = audit_checkpoints(out, quality, protocol)
    checkpoint_pairs = paired_metrics(metrics, quality, "checkpoint")
    reconstruction_pairs = paired_metrics(metrics, quality, "reconstruction")
    q_pairs = paired_quality(quality)
    candidates = assess_candidates(metrics, quality, seeds)
    summary, relative = summary_metrics(metrics, quality)
    outputs = {"accepted_quality_with_quota_audit.csv": quality, "checkpoint_selection_audit.csv": checkpoints,
               "training_probe_A_B_audit.csv": probes, "checkpoint_metadata_audit.csv": metadata,
               "paired_checkpoint_effects.csv": checkpoint_pairs, "paired_reconstruction_effects.csv": reconstruction_pairs,
               "paired_final_vs_selected_quality.csv": q_pairs, "controlled_candidate_assessment.csv": candidates,
               "validation_summary.csv": summary, "paired_gan_vs_no_augmentation.csv": relative}
    for name, frame in outputs.items(): frame.to_csv(out / name, index=False)
    prep = {fold: read_json(out / f"fold_{fold}" / "fold_preprocessing.json") for fold in FOLDS}
    configure_plotting(); figures = make_figures(out, relative, quality, probes, checkpoints, seeds)
    eligible = candidates[(candidates.fold == "main") & (candidates.policy == "patent_inverse") & candidates.controlled_candidate]
    lines = ["# GAN 重构权重与训练检查点优化实验报告", "",
             f"完成标记记录新训练 {complete['new_generator_trainings']} 个 GAN，实际核验 {len(checkpoints)} 个训练组、{len(metadata)} 个检查点、{len(quality)} 个最终生成集和 {len(metrics)} 次预测器拟合。本轮未评估测试期。",
             f"主验证原逆频数分支共有 {len(eligible)} 个配置同时满足完整三种子、最终物理与逐类配额验收、预测退化护栏及平均综合分数 < 1。该条件只标记后续受控候选。", "",
             "## 本轮隔离的优化因素", "",
             "三折共同使用 patent_inverse、5% 扩充、生成样本权重 0.25 和相同 RF/HGB/SVR 参数。形成重构权重 10/2 × 末轮/训练探针选择的 2×2 对照。DI/RI 协方差损失系数 0.2、矩匹配系数 5、峰值硬界、完整环境变量、训练配额采样及时间划分固定。这里没有改变协方差损失的有无或系数，不能重新宣称本轮证明其有效或无效。", "",
             "训练 A 探针在 40/60/80/100 轮中先检查各活跃类别至少存在一个匹配输出及物理方向，再以固定‘重构 + 5×矩’分数选择合格检查点；评分中的重构系数始终为 1，避免 R=2 因评分尺度较小自动获利。A/B 使用相同训练来源的历史、不同私有噪声，B 只审计不重选。每类至少一个匹配只说明类别覆盖，绝不代表最终逐类配额完成。无合格检查点明确记为失败，无末轮或真实样本回填。", "",
             "## 原交底书触发与方法扩展", "", "|折|训练截止|验证截止|B|原规则输出|", "|---|---|---|---:|---|"]
    for fold in FOLDS:
        r = prep[fold]; lines.append(f"|{fold}|{r['train_end']}|{r['validation_end']}|{r['clustering']['B']:.4f}|{r['original_trigger_output']}|")
    trigger_text = "三折均未满足触发条件，原规则应输出不扩充。" if all(r["original_trigger_output"] == "no_augmentation" for r in prep.values()) else "各折是否触发见上表，原规则输出单独保留。"
    lines += ["", "交底书 B < 0.6 才触发扩充。" + trigger_text + "本轮另设的 GAN 扩充是明确的方法扩展。全环境输入、条件 LSTM WGAN-GP、重构/矩损失、硬峰值边界、训练检查点选择和 capped 配额均不能称为交底书逐字复现。每个历史折独立重新拟合训练期预处理、AP、GAN 和预测器。", "",
              "## 主验证的固定逆频数 2×2 结果", "",
              "以下按实际可拟合种子统计，缺少种子不补值、不冒称三种子平均。物理失败但配额完整的诊断拟合仍保留，候选判断另看全部护栏。污染日由真实 PM2.5 > 75 定义；同一模型共享不扩充与相应真实重采样基线。"]
    table_metrics(lines, summary, "main", "patent_inverse")
    lines += ["", "## 单因素配对差", "",
              "检查点差 = 训练选择 − 末轮，仅在同折、同种子、同重构权重、同配额和同预测器下相减；负值表示检查点选择改善。缺少任意一臂的组不进入配对均值。"]
    append_pair_table(lines, checkpoint_pairs[checkpoint_pairs.policy == "patent_inverse"], "checkpoint")
    lines += ["", "重构差 = R=2 − R=10，仅在同折、同种子、同检查点策略、同配额和同预测器下相减。选择策略内可能选到不同轮次，所比较的是完整的固定选择规则，不能解释成两个权重在同一 epoch 的纯差。"]
    append_pair_table(lines, reconstruction_pairs[reconstruction_pairs.policy == "patent_inverse"], "reconstruction")
    lines += ["", "## 检查点选择与独立噪声审计", "",
              "|折|种子|配额|R|A 合格检查点数|所选轮次|所选 B 合格|末轮 B 合格|所选 A 分数|末轮 A 分数|", "|---|---:|---|---:|---:|---:|---|---|---:|---:|"]
    for r in checkpoints.sort_values(["fold", "policy", "reconstruction_weight", "seed"]).itertuples():
        lines.append(f"|{r.fold}|{int(r.seed)}|{r.policy}|{r.reconstruction_weight:g}|{r.n_A_qualified}|{int(r.selected_epoch) if pd.notna(r.selected_epoch) else '无合格'}|{flag(r.selected_B_qualified)}|{flag(r.final_B_qualified)}|{num(r.selected_A_score,5)}|{num(r.final_A_score,5)}|")
    selected = checkpoints[checkpoints.qualified_checkpoint_exists]
    lines += ["", f"存在 A 合格检查点的训练组为 {len(selected)}/{len(checkpoints)}；其中所选检查点通过 B 的组为 {int(selected.selected_B_qualified.sum())}/{len(selected)}。已逐组重算 A 选择并核验 PT 的 epoch、重构权重、固定物理/矩系数和硬峰值缓冲；B 失败不会重新选择，也不会隐藏。两个训练探针不提供独立数据泛化证据。", "",
              "## 最终实际生成集及逐类配额核验", "",
              "验收包含有限性、变量域、峰值零超限、DI 相关 ≤ 0、RI 代理相关 ≥ 0、类别匹配和 WS/DI/RI 恒等式。逐类日志请求量和接受量还必须与冻结配额完全一致，并与 synthetic.csv 实际类别数一致。", "",
              "|折|种子|配额|R|策略|轮次|接受/请求|逐类核验|DI 相关|RI 相关|最终可用|", "|---|---:|---|---:|---|---:|---:|---|---:|---:|---|"]
    for r in quality.sort_values(["fold", "policy", "reconstruction_weight", "seed", "checkpoint_strategy"]).itertuples():
        lines.append(f"|{r.fold}|{int(r.seed)}|{r.policy}|{r.reconstruction_weight:g}|{r.checkpoint_strategy}|{int(r.checkpoint_epoch) if pd.notna(r.checkpoint_epoch) else '无'}|{r.quota_accepted_total}/{r.quota_requested_total}|{flag(r.quota_audit_passed)}|{num(getattr(r,'corr_pm_di',np.nan),4)}|{num(getattr(r,'corr_pm_ri_proxy',np.nan),4)}|{flag(r.final_usable)}|")
    lines += ["", "末轮与训练选择的完整逐种子物理/配额变化见 paired_final_vs_selected_quality.csv；覆盖不足、无合格检查点和生成配额失败均为实际失败，未增加替代样本。峰值硬界是两臂共同条件，本轮不能据零超限率证明峰值软损失的独立贡献。RI_proxy = NO2 + MDA8 仍是代理量，相关方向不等于逐日化学因果证明。", "",
              "## 主验证候选及历史同参数确认", "",
              "|R|策略|模型|预测种子数|平均分数|三种子物理与配额|三种子预测护栏|受控候选|历史 2020 同参数|历史 2021 同参数|", "|---:|---|---|---:|---:|---|---|---|---|---|"]
    for r in candidates[(candidates.fold == "main") & (candidates.policy == "patent_inverse")].itertuples():
        historical = []
        for fold in FOLDS[1:]:
            g = candidates[(candidates.fold == fold) & (candidates.policy == r.policy) & np.isclose(candidates.reconstruction_weight,r.reconstruction_weight)
                           & (candidates.checkpoint_strategy == r.checkpoint_strategy) & (candidates.kind == r.kind)]
            historical.append(flag(g.controlled_candidate.iloc[0]) if len(g) == 1 else "缺失")
        lines.append(f"|{r.reconstruction_weight:g}|{r.checkpoint_strategy}|{r.kind.upper()}|{r.n_prediction_seeds}|{num(r.mean_score,4)}|{flag(r.all_final_physics_and_quota_passed)}|{flag(r.all_prediction_guards)}|{flag(r.controlled_candidate)}|{historical[0]}|{historical[1]}|")
    lines += ["", "候选要求每个种子整体误差不超过其不扩充基线 5%，两个固定时间半段分别不超过 10%，并要求完整三种子、所有最终物理/配额通过及平均综合分数 < 1。分数为可计算的整体/污染日/两半段误差比平均，低于 1 不保证每项误差都降低。历史确认使用同一配额、R、策略、权重和模型参数，各折训练探针独立选择 checkpoint；历史结果单独保留，不能挑一个较好年份替代总体结论。", "",
              "## 历史固定逆频数结果"]
    for fold in FOLDS[1:]:
        lines += ["", f"### {fold}"]; table_metrics(lines, summary, fold, "patent_inverse")
    lines += ["", "## capped_inverse 配额修复诊断（独立列示）", "",
              "此分支只在主验证固定 R=10、5% 扩充、0.25 样本权重，比较末轮与训练选择。它的配额分布与上述原逆频数 2×2 不同，不能混入核心重构配对或历史确认结论。"]
    table_metrics(lines, summary, "main", "capped_inverse")
    append_pair_table(lines, checkpoint_pairs[checkpoint_pairs.policy == "capped_inverse"], "checkpoint")
    trajectory = out / "legacy_training_trajectory_comparison.csv"
    if trajectory.exists():
        t = pd.read_csv(trajectory)
        lines += ["", f"已与上一轮 R=10 主验证轨迹比较 {len(t)} 组末轮参数，最大绝对参数差为 {num(t.max_final_generator_difference.max(),9)}。此核验检查探针是否改变旧轨迹，不能提供新的独立验证样本。"]
    lines += ["", "## 解释范围与完整明细", "",
              "本轮参数在本次训练前冻结，但优化动机来自已查看的主验证结果；主验证和历史年份都已用于前期诊断，因此不能称为预注册确认或盲测。未评价 2023-09 以后的既有测试期。最终数据上游 CTGAN 插补拟合范围未知，本轮时间隔离不能消除这一来源限制。三种子描述训练随机性，不能当作三份独立验证数据；SVR 的共同真实数据基线确定性也不增加样本量。", "",
              "所有失败和缺失均保留。报告只读取已有训练/预测产物，没有新增模型拟合。完整 CSV 包括 validation_summary.csv、controlled_candidate_assessment.csv、accepted_quality_with_quota_audit.csv、checkpoint_selection_audit.csv、checkpoint_metadata_audit.csv、training_probe_A_B_audit.csv、paired_checkpoint_effects.csv、paired_reconstruction_effects.csv 和 paired_final_vs_selected_quality.csv。", ""]
    for path in figures: lines += [f"![{path.stem}]({path.as_posix()})", ""]
    report = out / "GAN重构权重与检查点优化报告.md"; report.write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "checkpoint_reconstruction_report_complete.json", dict(completed=True, generator_trainings_audited=len(checkpoints),
               checkpoint_metadata_rows=len(metadata), generated_sets=len(quality), prediction_rows=len(metrics),
               selected_checkpoints=len(selected), selected_B_qualified=int(selected.selected_B_qualified.sum()),
               main_core_controlled_candidates=len(eligible), no_new_fitting=True, no_test_evaluation=True,
               failures_retained=True, report=str(report), figures=[str(x) for x in figures]))
    print(str(report))


if __name__ == "__main__":
    main()
