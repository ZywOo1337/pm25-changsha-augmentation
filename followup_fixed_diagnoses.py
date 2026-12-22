"""Fixed follow-up: full-feature real-data validation and hard peak rejection.

The peak rejection experiment reuses round-4 generator checkpoints. It never
clips values or substitutes real samples; quotas must be fully generated.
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
import optimize_quota_alignment as quota
import run_experiment as ex
from optimize_physical_acceptance import physics_acceptance
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round4", type=Path, default=ROOT/"outputs"/"optimization_20261013_round4_completed")
    parser.add_argument("--output", type=Path, default=ROOT/"outputs"/"fixed_followup_20261013")
    args = parser.parse_args()
    if not (args.round4/"round4_complete.json").exists():
        raise RuntimeError("Round 4 must complete first.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/"protocol_before_fitting.json").exists():
        raise FileExistsError("Use a fresh directory.")
    started = time.time()
    torch.set_num_threads(4)
    source = ROOT/"outputs"/"controlled_stable_pilot"
    parent = opt.Experiment(source, out)
    protocol = opt.read_json(args.round4/"protocol_before_training.json")
    specs = {tuple(k.split(":")):v for k,v in protocol["predictor_specs"].items()}
    seeds = [42,2026,3407]
    references = {f"{seed}:{role}":str(args.round4/f"seed_{seed}"/role/"model.pt")
                  for seed,role in itertools.product(seeds,["quota_full","quota_unconstrained"])}
    peak = float(parent.train.PM25.max())
    feature_names = [c for c in parent.data.columns if c not in {"Date","date","PM25","anomaly_score"}]
    ex.dump_json(out/"protocol_before_fitting.json", dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        seeds=seeds, ratio=.05, policy="patent_inverse", synthetic_weight=1., training_peak_max=peak,
        peak_experiment="Change only generated-sample acceptance: correct class AND PM25 <= training historical maximum. Resample rather than clip; recheck final covariance.",
        full_feature_experiment="Fixed original predictor parameters; all available environmental features versus patent selection; no GAN.",
        full_feature_names=feature_names, source_round4=str(args.round4),
        checkpoint_sha256={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in references.items()},
        no_test_evaluation=True, no_hyperparameter_search=True,
        original_trigger=parent.cluster["expansion_triggered"], strict_rule_output="no_augmentation",
        reason="Round 4 corrected RI direction in all quota/full seeds but soft peak penalty allowed exceedances; historical rolling baselines supported full environmental predictors.",
        limitations=["Hard acceptance and full features are explicit patent extensions.",
            "Previously reused validation set is diagnostic only.", "Old generator does not output every full-feature predictor input; no incomplete synthetic full-feature rows are fabricated."]))
    snapshot = out/"code_snapshot"
    snapshot.mkdir()
    for name in ["followup_fixed_diagnoses.py","optimize_quota_alignment.py","run_experiment.py","physics.py","optimize_experiment.py","optimize_physical_acceptance.py"]:
        shutil.copyfile(ROOT/name, snapshot/name)
    # First confirm that feature gains extend to the later, already used validation dates.
    real_rows, real_predictions = [], []
    for seed, kind, feature_set in itertools.product(seeds,["rf","hgb","svr"],["patent_selected","all_environment"]):
        names = parent.selected if feature_set=="patent_selected" else feature_names
        spec = specs["original_predictor",kind]
        model = opt.make_model(spec,seed).fit(parent.data.iloc[parent.train_ids][names].to_numpy(float), parent.y_train)
        prediction = model.predict(parent.data.iloc[parent.val_ids][names].to_numpy(float))
        real_rows.append(dict(seed=seed,kind=kind,feature_set=feature_set,**ex.metrics(parent.y_val,prediction)))
        real_predictions.append(pd.DataFrame(dict(seed=seed,kind=kind,feature_set=feature_set,
            date=parent.data.date.iloc[parent.val_ids].to_numpy(), observed_pm25=parent.y_val,predicted_pm25=prediction)))
    pd.DataFrame(real_rows).to_csv(out/"real_feature_validation.csv",index=False)
    pd.concat(real_predictions,ignore_index=True).to_csv(out/"real_feature_predictions.csv",index=False)
    parent.progress("full_feature_validation_complete", predictor_fits=len(real_rows))
    rows, qualities, predictions = [], [], []
    total = protocol["n_generated"]
    for seed, role in itertools.product(seeds,["quota_unconstrained","quota_full"]):
        generator, cfg = quota.load_generator(Path(references[f"{seed}:{role}"]),parent)
        cfg = dict(cfg, generation_peak_max=peak)
        frame, completion = ex.generate_pool(generator,parent.mapping,
            parent.context[parent.train_ids-parent.length],parent.train_ids,parent.labels,parent.counts,total,
            parent.primitives,parent.selected,parent.centers,parent.cluster,cfg,seed,parent.device)
        folder = out/f"seed_{seed}"/role
        folder.mkdir(parents=True,exist_ok=True)
        frame.to_csv(folder/"synthetic_peak_rejection.csv",index=False)
        completion.to_csv(folder/"quota_completion.csv",index=False)
        check = physics_acceptance(frame,parent.train)
        qualities.append(dict(seed=seed,role=role,quota_complete=len(frame)==total,**check))
        parent.progress("peak_rejection_generation_complete",seed=seed,role=role,n_generated=len(frame),
            quota_complete=len(frame)==total,physics_passed=check["passed"],corr_pm_ri_proxy=check.get("corr_pm_ri_proxy"))
        pd.DataFrame(qualities).to_csv(out/"peak_rejection_physics.csv",index=False)
        if len(frame)==total:
            for (panel,kind),spec in specs.items():
                result,model=parent.evaluate(spec,"same_day",frame,1.,seed)
                rows.append(dict(seed=seed,role=role,panel=panel,kind=kind,**result))
                prediction=model.predict(parent.features("same_day",spec["calendar"],parent.val_ids))
                predictions.append(pd.DataFrame(dict(seed=seed,role=role,panel=panel,kind=kind,
                    date=parent.data.date.iloc[parent.val_ids].to_numpy(),observed_pm25=parent.y_val,predicted_pm25=prediction)))
        del generator
    validation = pd.DataFrame(rows)
    validation.to_csv(out/"peak_rejection_validation.csv",index=False)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"peak_rejection_predictions.csv",index=False)
    previous = pd.read_csv(args.round4/"fixed_validation_metrics.csv")
    assessments = []
    for (panel,kind,role),group in validation.groupby(["panel","kind","role"]):
        ref=previous[(previous.panel==panel)&(previous.kind==kind)&(previous.role=="no_augmentation")].set_index("seed")
        checks=pd.DataFrame(qualities)
        checks=checks[checks.role==role]
        guard=len(group)==3 and all(opt.passes_guard(r,ref.loc[r["seed"]]) for r in group.to_dict("records"))
        physics=bool(len(checks)==3 and checks.passed.all() and checks.quota_complete.all())
        score=float(np.mean([opt.validation_score(r,ref.loc[r["seed"]]) for r in group.to_dict("records")]))
        assessments.append(dict(panel=panel,kind=kind,role=role,mean_score=score,all_prediction_guards=bool(guard),
            all_physics_guards=physics,eligible_controlled_candidate=bool(role=="quota_full" and guard and physics and score<1),
            strict_rule_deployment=False))
    pd.DataFrame(assessments).to_csv(out/"peak_rejection_assessment.csv",index=False)
    write_report(out,pd.DataFrame(real_rows),validation,pd.DataFrame(qualities),previous,assessments)
    ex.dump_json(out/"fixed_followup_complete.json",dict(completed=True,no_test_evaluation=True,
        predictor_fits=len(real_rows)+len(rows),new_generator_training=0,
        elapsed_seconds=time.time()-started,all_failed_and_successful_arms_retained=True))
    parent.progress("fixed_followup_complete",predictor_fits=len(real_rows)+len(rows),elapsed_seconds=time.time()-started)


def write_report(out,real,filtered,quality,previous,assessments):
    summary=real.groupby(["kind","feature_set"])[["rmse_all","rmse_pollution"]].mean()
    lines=["# 固定后续实验：全环境特征与峰值拒绝验收","",
        "没有新增超参数网格，也没有评估测试期。本轮沿用已完成第四轮生成器，只改变峰值接受条件；另用真实数据确认全环境特征在 2022-03～2023-08 验证期的表现。该验证期已反复使用，结果属于诊断。","",
        "## 全环境特征的后期验证","",
        "固定原预测器参数、不加日历、不扩充，三种子均值。两个特征分支使用完全相同的 2550 条训练终点。","",
        "|模型|原筛选全体 RMSE|全环境全体 RMSE|变化|原筛选污染 RMSE|全环境污染 RMSE|变化|","|---|---:|---:|---:|---:|---:|---:|"]
    for kind in ["rf","hgb","svr"]:
        a=summary.loc[kind,"patent_selected"];b=summary.loc[kind,"all_environment"]
        lines.append(f"|{kind.upper()}|{a.rmse_all:.3f}|{b.rmse_all:.3f}|{100*(b.rmse_all/a.rmse_all-1):+.2f}%|{a.rmse_pollution:.3f}|{b.rmse_pollution:.3f}|{100*(b.rmse_pollution/a.rmse_pollution-1):+.2f}%|")
    lines += ["","这些变化来自预测器输入改进，不能归为生成器或物理损失的增益。现有生成器没有生成全部新增环境列，所以本轮没有把缺失的合成列用真实值拼接后冒充完整联合生成。","",
        "## 峰值拒绝后的实际生成集","",
        "保留原始 5% 逆频率配额。每次生成候选先做类别匹配，并拒绝 PM2.5 高于训练历史最大值 265.7 的样本；继续生成直到配额完成或达到预先设定的尝试上限。没有裁剪输出值或补入真实样本。该硬验收是明确扩展，不是原峰值软损失自身保证的结果。","",
        "|种子|软损失分支|配额完整|全部物理检查|PM–DI 相关|PM–RI 相关|峰值超限率|","|---:|---|---|---|---:|---:|---:|"]
    for r in quality.to_dict("records"):
        lines.append(f"|{r['seed']}|{r['role']}|{r['quota_complete']}|{r['passed']}|{r['corr_pm_di']:.4f}|{r['corr_pm_ri_proxy']:.4f}|{r['peak_exceedance_rate']:.3f}|")
    lines += ["","## 峰值拒绝与预测误差的取舍","",
        "以下均为三种子均值。‘拒绝前’沿用第四轮原采样结果，‘拒绝后’只增加峰值接受条件；所有分支的样本权重为 1。","",
        "|预测器|模型|软损失分支|不扩充全体 RMSE|拒绝前全体|拒绝后全体|不扩充污染 RMSE|拒绝前污染|拒绝后污染|","|---|---|---|---:|---:|---:|---:|---:|---:|"]
    base=previous.groupby(["panel","kind","role"])[["rmse_all","rmse_pollution"]].mean()
    new=filtered.groupby(["panel","kind","role"])[["rmse_all","rmse_pollution"]].mean()
    for (panel,kind,role),b in new.iterrows():
        a=base.loc[panel,kind,role];ref=base.loc[panel,kind,"no_augmentation"]
        lines.append(f"|{panel}|{kind.upper()}|{role}|{ref.rmse_all:.3f}|{a.rmse_all:.3f}|{b.rmse_all:.3f}|{ref.rmse_pollution:.3f}|{a.rmse_pollution:.3f}|{b.rmse_pollution:.3f}|")
    eligible=[r for r in assessments if r['eligible_controlled_candidate']]
    lines += ["",f"有 {len(eligible)} 个完整软约束候选同时通过三种子实际物理检查、配额与预测退化护栏，且验证综合分数优于不扩充；详见 peak_rejection_assessment.csv。","",
        "原 B≥0.6，所以严格专利触发规则的部署结果仍是不扩充。通过生成集符号检查不构成真实化学机制或独立泛化效果证明。后续若采用全环境特征与 GAN 联合实验，须扩展联合生成变量、在每个时间折内重拟合，保留原筛选基线和同配额无软约束对照。","",
        "详细文件：real_feature_validation.csv、peak_rejection_physics.csv、peak_rejection_validation.csv、peak_rejection_assessment.csv、各种子配额完成与生成样本。",""]
    (out/"固定后续实验报告.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
