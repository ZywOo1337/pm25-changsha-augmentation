"""Round 4: fixed, paired experiment on training/deployment distribution mismatch.

No test evaluation or parameter search. Existing models are reused for the
uniform-class arms; quota-aligned arms change only generator sampling mass.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import itertools
from pathlib import Path
import shutil
import time

import optimize_experiment as opt
import run_experiment as ex
from optimize_physical_acceptance import physics_acceptance
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 2026, 3407]
ROLES = ["no_augmentation", "bootstrap", "uniform_unconstrained", "uniform_full",
         "quota_unconstrained", "quota_full"]


def weighted_corr(a, b, weights):
    weights = weights / weights.sum()
    a = a - weights @ a
    b = b - weights @ b
    return float((weights @ (a*b)) / np.sqrt((weights @ a**2)*(weights @ b**2)))


def checkpoint_path(batch, source, seed, physical):
    if seed == 42:
        return batch/"round2_generators"/"full_std_0.2"/"model.pt" if physical else source/"seed_42"/"unconstrained"/"model.pt"
    return batch/"replication"/f"seed_{seed}"/("selected_full" if physical else "unconstrained")/"model.pt"


def load_generator(path, parent):
    saved = torch.load(path, map_location=parent.device, weights_only=True)
    cfg = saved["config"]
    means = saved["generator"]["class_means"].detach().cpu().numpy()
    generator = ex.Generator(len(parent.primitives), cfg, means).to(parent.device)
    generator.load_state_dict(saved["generator"])
    generator.eval()
    return generator, cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"outputs"/"optimization_20261013_round4")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/"protocol_before_training.json").exists():
        raise FileExistsError("Use a fresh output directory; existing results are preserved.")
    started = time.time()
    torch.set_num_threads(4)
    source = ROOT/"outputs"/"controlled_stable_pilot"
    batch = ROOT/"outputs"/"optimization_20261013_batch1"
    parent = opt.Experiment(source, out)
    labels = parent.labels[parent.train_ids]
    total = round(len(parent.train_ids)*.05)
    quotas = ex.exact_quotas(parent.counts, total)
    full_reference = torch.load(checkpoint_path(batch, source, 42, True), map_location="cpu", weights_only=True)
    cfg = dict(full_reference["config"])
    cfg.update(gan_class_balanced=True, gan_class_probabilities=(quotas/quotas.sum()).tolist())
    optimized = opt.read_json(batch/"predictor_specs.json")
    specs = {(panel, kind): opt.model_grid(kind, "same_day")[0] if panel == "original_predictor" else optimized[f"same_day:{kind}"]
             for panel, kind in itertools.product(["original_predictor", "optimized_predictor"], ["rf", "hgb", "svr"])}
    references = {f"{seed}:{physical}": str(checkpoint_path(batch, source, seed, physical))
                  for seed, physical in itertools.product(SEEDS, [False, True])}
    protocol = dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        seeds=SEEDS, task="same_day", ratio=.05, n_generated=total, policy="patent_inverse",
        synthetic_weight=1., generator_config=cfg, predictor_specs={f"{a}:{b}":v for (a,b),v in specs.items()},
        roles=ROLES, existing_checkpoints=references,
        checkpoint_sha256={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in references.items()},
        purpose="Change only training class probabilities to match fixed integer generation quotas; paired full versus unconstrained soft-loss controls.",
        original_B=parent.cluster["B"], original_trigger=parent.cluster["expansion_triggered"],
        forced_augmentation_for_diagnostic=True, strict_rule_output="no_augmentation",
        no_test_evaluation=True, no_hyperparameter_search=True,
        limitations=["Architecture, GP, supervised warmup, class conditioning and additional losses remain earlier explicit extensions.",
                     "Unconstrained means no peak/covariance soft losses; domain and algebraic constraints are shared.",
                     "RI_proxy=NO2+MDA8 remains an assumed proxy; source O3 daily aggregation is unspecified.",
                     "Previously reused validation periods are diagnostic, not independent confirmation."])
    ex.dump_json(out/"protocol_before_training.json", protocol)
    snapshot = out/"code_snapshot"
    snapshot.mkdir()
    for name in ["optimize_quota_alignment.py", "run_experiment.py", "physics.py", "optimize_experiment.py", "optimization_utils.py", "optimize_physical_acceptance.py"]:
        shutil.copyfile(ROOT/name, snapshot/name)
    pd.DataFrame({"cluster":np.arange(len(quotas)), "original_count":parent.counts,
                  "eligible_count":np.bincount(labels), "fixed_quota":quotas}).to_csv(out/"fixed_quotas.csv", index=False)
    train_endpoints = parent.data.iloc[parent.train_ids]
    distributions = {
        "natural": np.ones(len(labels)),
        "uniform_class": ex.generator_sampling_weights(labels),
        "continuous_inverse": ex.generator_sampling_weights(labels, 1./parent.counts),
        "rounded_final_quota": ex.generator_sampling_weights(labels, quotas),
    }
    diagnostics = []
    for name, weights in distributions.items():
        weights = weights/weights.sum()
        diagnostics.append(dict(distribution=name,
            corr_pm_di=weighted_corr(train_endpoints.PM25.to_numpy(), train_endpoints.DI.to_numpy(), weights),
            corr_pm_ri_proxy=weighted_corr(train_endpoints.PM25.to_numpy(), train_endpoints.RI_proxy.to_numpy(), weights),
            mean_pm25=float(weights @ train_endpoints.PM25.to_numpy()),
            effective_sample_size=float(1./np.square(weights).sum())))
    pd.DataFrame(diagnostics).to_csv(out/"real_distribution_diagnostics.csv", index=False)
    parent.progress("round4_protocol_frozen", ratio=.05, total=total,
                    maximum_class_share=float(quotas.max()/total), train_reference=diagnostics)
    metrics_rows, quality_rows, predictions = [], [], []
    for seed in SEEDS:
        frames = {"no_augmentation":None}
        rng = np.random.default_rng(seed+811)
        chosen = np.concatenate([rng.choice(parent.train_ids[labels==i], size=q, replace=True)
                                 for i,q in enumerate(quotas) if q])
        bootstrap = parent.data.iloc[chosen][parent.full_names].copy().reset_index(drop=True)
        bootstrap["context_id"] = chosen
        bootstrap["requested_cluster"] = parent.labels[chosen]
        bootstrap["assigned_cluster"] = parent.labels[chosen]
        frames["bootstrap"] = bootstrap
        for sampler, physical in itertools.product(["uniform", "quota"], [False, True]):
            role = sampler+("_full" if physical else "_unconstrained")
            folder = out/f"seed_{seed}"/role
            if sampler == "uniform":
                path = checkpoint_path(batch, source, seed, physical)
                generator, use_cfg = load_generator(path, parent)
            else:
                use_cfg = dict(cfg)
                variant = "full" if physical else "unconstrained"
                parent.progress("quota_generator_started", seed=seed, role=role)
                generator = ex.train_gan(parent.context[:len(parent.train_ids)], parent.real, parent.mapping,
                    use_cfg, variant, seed, folder, parent.device, labels)
            # Same contexts/noise RNG for all generator arms of each seed.
            frame, completion = ex.generate_pool(generator, parent.mapping,
                parent.context[:len(parent.train_ids)], parent.train_ids, parent.labels, parent.counts,
                total, parent.primitives, parent.selected, parent.centers, parent.cluster,
                use_cfg, seed, parent.device)
            folder.mkdir(parents=True, exist_ok=True)
            frame.to_csv(folder/"synthetic_fixed_ratio.csv", index=False)
            completion.to_csv(folder/"quota_completion.csv", index=False)
            frames[role] = frame
            check = physics_acceptance(frame, parent.train)
            check.update(quota_complete=len(frame)==total)
            quality_rows.append(dict(seed=seed, role=role, **check))
            parent.progress("generator_evaluated", seed=seed, role=role,
                n_generated=len(frame), physics_passed=check["passed"], quota_complete=check["quota_complete"],
                corr_pm_ri_proxy=check.get("corr_pm_ri_proxy"))
            pd.DataFrame(quality_rows).to_csv(out/"actual_augmentation_physics.csv", index=False)
            del generator
        for role, (panel, kind) in itertools.product(ROLES, specs):
            frame = frames[role]
            if frame is not None and len(frame) != total:
                parent.progress("prediction_skipped_incomplete_quota", seed=seed, role=role, panel=panel, kind=kind)
                continue
            result, model = parent.evaluate(specs[panel,kind], "same_day", frame, 1., seed)
            metrics_rows.append(dict(seed=seed, role=role, panel=panel, kind=kind, **result))
            pred = model.predict(parent.features("same_day", specs[panel,kind]["calendar"], parent.val_ids))
            predictions.append(pd.DataFrame(dict(seed=seed, role=role, panel=panel, kind=kind,
                date=parent.data.date.iloc[parent.val_ids].to_numpy(), observed_pm25=parent.y_val,
                predicted_pm25=pred)))
        pd.DataFrame(metrics_rows).to_csv(out/"fixed_validation_metrics.csv", index=False)
        pd.concat(predictions, ignore_index=True).to_csv(out/"validation_predictions.csv", index=False)
        parent.progress("round4_seed_complete", seed=seed, prediction_fits=len(metrics_rows))
    data = pd.DataFrame(metrics_rows)
    quality = pd.DataFrame(quality_rows)
    aggregate = data.groupby(["panel","kind","role"])[["rmse_all","rmse_pollution"]].agg(["mean","std"]).reset_index()
    aggregate.columns = ["_".join(c).rstrip("_") for c in aggregate.columns]
    eligibility = []
    for (panel, kind, role), group in data.groupby(["panel", "kind", "role"]):
        refs = data[(data.panel==panel)&(data.kind==kind)&(data.role=="no_augmentation")].set_index("seed")
        group = group.sort_values("seed")
        row = dict(panel=panel, kind=kind, role=role, all_three_seeds=len(group)==3,
            mean_score=float(np.mean([opt.validation_score(r, refs.loc[r["seed"]]) for r in group.to_dict("records")])),
            all_prediction_guards=all(opt.passes_guard(r, refs.loc[r["seed"]]) for r in group.to_dict("records")))
        checks = quality[quality.role==role]
        row["all_physics_and_quota_guards"] = bool(len(checks)==3 and checks.passed.all() and checks.quota_complete.all())
        row["eligible_controlled_candidate"] = bool(role.endswith("_full") and row["all_three_seeds"] and
            row["all_prediction_guards"] and row["all_physics_and_quota_guards"] and row["mean_score"] < 1.)
        row["strict_rule_deployment"] = role == "no_augmentation"
        eligibility.append(row)
    pd.DataFrame(eligibility).to_csv(out/"fixed_candidate_assessment.csv", index=False)
    aggregate.to_csv(out/"three_seed_validation_summary.csv", index=False)
    effect_rows = []
    for panel, kind, sampler, seed in itertools.product(["original_predictor","optimized_predictor"], ["rf","hgb","svr"], ["uniform","quota"], SEEDS):
        subset = data[(data.panel==panel)&(data.kind==kind)&(data.seed==seed)].set_index("role")
        if sampler+"_full" not in subset.index or sampler+"_unconstrained" not in subset.index:
            continue
        effect_rows.append(dict(panel=panel, kind=kind, sampler=sampler, seed=seed,
            delta_rmse_all=float(subset.loc[sampler+"_full","rmse_all"]-subset.loc[sampler+"_unconstrained","rmse_all"]),
            delta_rmse_pollution=float(subset.loc[sampler+"_full","rmse_pollution"]-subset.loc[sampler+"_unconstrained","rmse_pollution"])))
    pd.DataFrame(effect_rows).to_csv(out/"paired_physics_loss_effects.csv", index=False)
    write_report(out, diagnostics, aggregate, quality, eligibility, effect_rows, parent.cluster["B"])
    ex.dump_json(out/"round4_complete.json", dict(completed=True, elapsed_seconds=time.time()-started,
        seeds=SEEDS, newly_trained_generators=6, reused_generators=6, validation_fits=len(data),
        test_evaluation_count=0, failed_quota_arms=int((~quality.quota_complete).sum()),
        failed_physical_arms=int((~quality.passed).sum()), original_trigger_preserved_in_deployment=True))
    parent.progress("round4_complete", elapsed_seconds=time.time()-started, validation_fits=len(data), test_evaluations=0)


def write_report(out, diagnostics, aggregate, quality, eligibility, effects, balance):
    names = dict(no_augmentation="不扩充（原触发规则输出）", bootstrap="真实样本重复对照",
        uniform_unconstrained="均匀类别训练／无软约束", uniform_full="均匀类别训练／完整软约束",
        quota_unconstrained="配额一致训练／无软约束", quota_full="配额一致训练／完整软约束")
    lines = ["# 第四轮：训练采样与逆频率生成配额的一致性实验", "",
        "本轮完成固定方案的三随机种子实验。任务为当天环境条件回归 PM2.5；不使用测试集评估，也不搜索超参数。",
        f"原 AP 聚类 B={balance:.6f}≥0.6，因此按照原触发规则应不扩充。下面四个 GAN 分支均为强制扩充的机制诊断，不称作严格专利复现。",
        "", "## 为什么这样优化", "",
        "先检查真实样本在不同配额下的相关方向，再将生成器训练时的类别概率与最终生成配额一致。每条训练样本的抽样权重为 q_i/N_i；q_i 是最终逆频率整数配额，N_i 是该类拥有连续历史窗口的真实样本数。",
        "两个采样分支各设完整软约束和无软约束对照；两者共享非负投影与 DI/RI 定义，因此‘无软约束’不是完全没有物理限制。",
        "固定扩充 5%（128 条），使用原始逆频率配额，合成样本权重为 1；保留全部三个种子，记录配额失败和物理检查失败，不以真实行替代失败生成。",
        "", "|真实样本的加权分布|PM–DI 相关|PM–RI 代理量相关|加权 PM 均值|", "|---|---:|---:|---:|"]
    for row in diagnostics:
        lines.append(f"|{row['distribution']}|{row['corr_pm_di']:.4f}|{row['corr_pm_ri_proxy']:.4f}|{row['mean_pm25']:.2f}|")
    lines += ["", "这组诊断说明整体相关方向会随类别配额变化。它不能证明化学机制错误，也不能把全局协方差约束解释为逐日因果规律。RI 使用 NO₂+MDA8 代理，仍存在交底书 O₃ 统计口径未明确的限制。", "", "## 最终实际扩充集的检查", "",
        "|种子|生成分支|配额完整|物理检查通过|PM–DI 相关|PM–RI 相关|峰值超限率|", "|---:|---|---|---|---:|---:|---:|"]
    for row in quality.to_dict("records"):
        lines.append(f"|{row['seed']}|{names[row['role']]}|{row['quota_complete']}|{row['passed']}|{row['corr_pm_di']:.4f}|{row['corr_pm_ri_proxy']:.4f}|{row['peak_exceedance_rate']:.3f}|")
    lines += ["", "## 验证集表现（三种子均值 ± 标准差）", "",
        "original_predictor 使用原先 RF/HGB/SVR 参数和五个筛选环境特征，不加日历；optimized_predictor 使用前轮固定的调优参数和日历。各分支在各自相同预测器内比较。该验证集已在前轮反复使用，因此本轮结果只用于诊断。", "",
        "|预测器配置|模型|扩充分支|全体 RMSE|污染日 RMSE|", "|---|---|---|---:|---:|"]
    for row in aggregate.to_dict("records"):
        lines.append(f"|{row['panel']}|{row['kind'].upper()}|{names[row['role']]}|{row['rmse_all_mean']:.3f} ± {row['rmse_all_std']:.3f}|{row['rmse_pollution_mean']:.3f} ± {row['rmse_pollution_std']:.3f}|")
    lines += ["", "## 物理化学软损失的配对效果", "",
        "差值 = 完整软约束 − 无软约束；负值表示误差下降。固定采样方法、配额、预测器、种子后比较。", "",
        "|预测器配置|模型|训练采样|全体 RMSE 平均差|污染日 RMSE 平均差|污染误差下降种子数|", "|---|---|---|---:|---:|---:|"]
    paired = pd.DataFrame(effects)
    for (panel, kind, sampler), group in paired.groupby(["panel","kind","sampler"]):
        lines.append(f"|{panel}|{kind.upper()}|{sampler}|{group.delta_rmse_all.mean():+.3f}|{group.delta_rmse_pollution.mean():+.3f}|{int((group.delta_rmse_pollution<0).sum())}/3|")
    candidates = [r for r in eligibility if r["eligible_controlled_candidate"]]
    lines += ["", "## 本轮结论与后续决策", "",
        f"完整软约束的诊断候选中，{len(candidates)} 个‘预测器配置×模型×采样分支’同时通过三种子的配额、物理、预测退化护栏，并且验证综合分数优于不扩充。候选详见 fixed_candidate_assessment.csv。",
        "若某分支相关方向改善而 RMSE 变差，应记作约束与预测目标存在取舍，不能宣布优化成功；若只在污染日改善，也不能说整体性能提高。",
        "严格原触发规则本轮依然选择不扩充。后续应优先核实 RI 数据口径，并使用重新拟合预处理与生成器的时间滚动验证来确认候选；不继续对已有测试集挑参数。",
        "现有生成器结构、梯度惩罚、监督预训练、类别条件、重构与矩损失仍是前轮的明确扩展，本轮仅改变训练采样分布，并没有解决交底书 WGAN/概率停止条件之间的矛盾。",
        "", "结果文件：real_distribution_diagnostics.csv、fixed_quotas.csv、actual_augmentation_physics.csv、fixed_validation_metrics.csv、paired_physics_loss_effects.csv、fixed_candidate_assessment.csv。训练配置与代码快照在运行前保存。", ""]
    (out/"第四轮配额一致性实验报告.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
