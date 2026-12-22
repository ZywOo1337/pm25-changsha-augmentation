"""Report the frozen complete-environment experiment, never fit or train.

Only a completed three-fold run can produce the final Chinese report. All
failed physical checks remain visible and paired effects use identical arms.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
ROLES = ["no_augmentation", "bootstrap", "no_covariance", "covariance"]
ROLE_NAMES = {"no_augmentation": "真实数据", "bootstrap": "真实重采样",
              "no_covariance": "GAN 无协方差损失", "covariance": "GAN 有协方差损失"}
COLORS = ["#566476", "#C29244", "#629ABD", "#398168"]
KINDS = ["rf", "hgb", "svr"]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def as_bool(series):
    """Read CSV booleans safely, including absent/failed diagnostic cells."""
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])


def number(value, places=3):
    return f"{float(value):.{places}f}" if pd.notna(value) and np.isfinite(float(value)) else "缺失"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def configure_plotting():
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next((x for x in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"] if x in available), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False,
                         "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180})


def compare_panel(metrics, fold, policy, weight):
    base = metrics[(metrics.fold == fold) & (metrics.role == "no_augmentation")]
    arms = metrics[(metrics.fold == fold) & (metrics.policy == policy)
                   & np.isclose(metrics.synthetic_weight, weight) & (metrics.role != "no_augmentation")]
    return pd.concat([base, arms], ignore_index=True)


def draw_bars(axis, panel, metric):
    width = .19
    x = np.arange(len(KINDS))
    for index, role in enumerate(ROLES):
        means, errors = [], []
        for kind in KINDS:
            values = panel[(panel.role == role) & (panel.kind == kind)][metric].dropna()
            means.append(values.mean() if len(values) else np.nan)
            errors.append(values.std(ddof=1) if len(values) > 1 else 0.)
        axis.bar(x + (index - 1.5) * width, means, width, color=COLORS[index],
                 label=ROLE_NAMES[role], yerr=errors, capsize=2,
                 error_kw={"elinewidth": .8})
    axis.set_xticks(x, [x.upper() for x in KINDS])
    axis.set_ylabel("RMSE（μg/m³）")
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)


def rmse_figures(out, metrics, protocol):
    paths = []
    profiles = [(p, w) for p in protocol["main_policies"] for w in protocol["main_synthetic_weights"]]
    for metric, title, filename in [("rmse_all", "主验证：全体日期误差", "main_overall_rmse.png"),
                                    ("rmse_pollution", "主验证：污染日误差（真实 PM2.5 > 75）", "main_pollution_rmse.png")]:
        figure, axes = plt.subplots(2, 2, figsize=(11, 7), squeeze=False)
        for axis, (policy, weight) in zip(axes.flat, profiles):
            draw_bars(axis, compare_panel(metrics, "main", policy, weight), metric)
            axis.set_title(f"{policy}；生成样本权重 {weight:g}", fontsize=11)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        figure.suptitle(title, y=.99, fontsize=14)
        figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .945), ncol=4, frameon=False)
        figure.text(.5, .012, "柱为已有拟合结果的种子均值，具体种子数见表；误差线为种子间标准差，失败不补值。", ha="center", fontsize=9)
        figure.tight_layout(rect=(0, .04, 1, .87))
        path = out / "figures" / filename
        figure.savefig(path)
        plt.close(figure)
        paths.append(path)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), squeeze=False)
    for row, fold in enumerate(["historical_2020", "historical_2021"]):
        for column, metric in enumerate(["rmse_all", "rmse_pollution"]):
            axis = axes[row, column]
            draw_bars(axis, compare_panel(metrics, fold, "capped_inverse", .25), metric)
            axis.set_title(f"{fold}：{'全体日期' if column == 0 else '污染日'}", fontsize=11)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.suptitle("历史前向验证：预固定 capped_inverse、权重 0.25", y=.99, fontsize=14)
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .945), ncol=4, frameon=False)
    figure.text(.5, .012, "每折独立重新拟合训练期预处理、AP、GAN 和预测器；历史折仍属诊断。", ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .04, 1, .87))
    path = out / "figures" / "historical_rmse.png"
    figure.savefig(path)
    plt.close(figure)
    paths.append(path)
    return paths


def physics_figure(out, quality):
    main = quality[quality.fold == "main"].sort_values(["policy", "seed", "role"])
    labels = [f"{r.policy.replace('patent_inverse', '逆频数').replace('capped_inverse', '限额逆频数')}\n{int(r.seed)} {'有' if r.role == 'covariance' else '无'}协方差"
              for r in main.itertuples()]
    x = np.arange(len(main))
    colors = [COLORS[3] if r == "covariance" else COLORS[2] for r in main.role]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), squeeze=False)
    for axis, key, title in [(axes[0, 0], "corr_pm_di", "扩散先验：PM2.5 与 DI 相关（应 ≤ 0）"),
                             (axes[0, 1], "corr_pm_ri_proxy", "RI 代理先验：相关（应 ≥ 0）")]:
        axis.bar(x, main[key], color=colors)
        axis.axhline(0, color="#333333", lw=.8)
        axis.set_title(title)
        axis.set_ylim(-1, 1)
        axis.set_ylabel("实际接受生成集 Pearson 相关")
    axes[1, 0].bar(x, main.peak_exceedance_rate * 100, color=colors)
    axes[1, 0].set_title("超过训练历史最大 PM2.5 的比例")
    axes[1, 0].set_ylabel("超限比例（%）")
    if main.peak_exceedance_rate.max() == 0:
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].text(.5, .65, "所有实际生成集超限率为 0", transform=axes[1, 0].transAxes, ha="center")
    axes[1, 1].bar(x, main.quota_acceptance_fraction, color=colors)
    axes[1, 1].axhline(1, color="#333333", lw=.8, ls="--")
    axes[1, 1].set_title("按各类配额日志核对接受量 / 请求量")
    axes[1, 1].set_ylabel("配额完成比例")
    axes[1, 1].set_ylim(0, 1.1)
    for axis in axes.flat:
        axis.set_xticks(x, labels, rotation=55, ha="right", fontsize=7)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    figure.suptitle("主验证 GAN：实际接受生成集物理与配额检查", y=.995, fontsize=14)
    figure.tight_layout(rect=(0, 0, 1, .95))
    path = out / "figures" / "main_accepted_physics.png"
    figure.savefig(path)
    plt.close(figure)
    return path


def audit_quotas(out, quality):
    records = []
    for r in quality.to_dict("records"):
        folder = out / f"fold_{r['fold']}" / f"seed_{int(r['seed'])}" / r["policy"] / r["role"]
        completion = pd.read_csv(folder / "quota_completion.csv")
        quota = read_json(out / f"fold_{r['fold']}" / f"quota_{r['policy']}.json")
        actual = np.zeros(len(quota["quotas"]), dtype=int)
        actual[completion.cluster.to_numpy(int)] = completion.accepted.to_numpy(int)
        expected = np.asarray(quota["quotas"], dtype=int)
        r.update(quota_log_matches=bool(np.array_equal(actual, expected)),
                 quota_requested_total=int(expected.sum()), quota_accepted_total=int(actual.sum()),
                 quota_acceptance_fraction=float(actual.sum() / max(expected.sum(), 1)),
                 nonfinite_candidates=int(completion.nonfinite_candidates.sum()),
                 candidate_attempts=int(completion.attempted.sum()))
        records.append(r)
    return pd.DataFrame(records)


def paired_effects(metrics, quality):
    keys = ["fold", "seed", "policy", "synthetic_weight", "kind"]
    no = metrics[metrics.role == "no_covariance"]
    yes = metrics[metrics.role == "covariance"]
    pairs = yes.merge(no, on=keys, suffixes=("_covariance", "_no_covariance"), validate="one_to_one")
    keep = pairs[keys].copy()
    for metric in ["rmse_all", "rmse_pollution", "score"]:
        keep[f"{metric}_covariance"] = pairs[f"{metric}_covariance"]
        keep[f"{metric}_no_covariance"] = pairs[f"{metric}_no_covariance"]
        keep[f"delta_{metric}"] = pairs[f"{metric}_covariance"] - pairs[f"{metric}_no_covariance"]
    guards = quality[quality.role == "covariance"][["fold", "seed", "policy", "passed", "quota_log_matches"]]
    keep = keep.merge(guards, on=["fold", "seed", "policy"], how="left", validate="many_to_one")
    return keep


def candidate_assessments(metrics, quality, seeds):
    rows = []
    covariance = metrics[(metrics.fold == "main") & (metrics.role == "covariance")]
    for (policy, weight, kind), group in covariance.groupby(["policy", "synthetic_weight", "kind"]):
        q = quality[(quality.fold == "main") & (quality.policy == policy) & (quality.role == "covariance")]
        complete = sorted(group.seed.astype(int).tolist()) == sorted(seeds)
        physics = (sorted(q.seed.astype(int).tolist()) == sorted(seeds)
                   and bool(q.passed.all()) and bool(q.quota_log_matches.all()))
        guard = complete and bool(group.prediction_guard.all())
        mean_score = float(group.score.mean())
        rows.append(dict(policy=policy, synthetic_weight=weight, kind=kind, n_seeds=len(group),
                         mean_score=mean_score, all_seeds_present=complete,
                         all_physics_guards=physics, all_prediction_guards=guard,
                         eligible_controlled_candidate=bool(complete and physics and guard and mean_score < 1)))
    return pd.DataFrame(rows, columns=["policy", "synthetic_weight", "kind", "n_seeds", "mean_score",
                                      "all_seeds_present", "all_physics_guards", "all_prediction_guards",
                                      "eligible_controlled_candidate"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "full_environment_gan_20261013")
    args = parser.parse_args()
    out = args.output.resolve()
    if not (out / "full_environment_complete.json").exists():
        raise RuntimeError("Three-fold training is incomplete; a final report cannot be produced.")
    complete = read_json(out / "full_environment_complete.json")
    if not complete.get("completed"):
        raise RuntimeError("Completion marker does not confirm completed training.")
    protocol = read_json(out / "protocol_before_training.json")["protocol"]
    metrics = pd.read_csv(out / "validation_metrics.csv", float_precision="round_trip")
    quality = pd.read_csv(out / "accepted_quality.csv", float_precision="round_trip")
    metrics["prediction_guard"] = as_bool(metrics.prediction_guard)
    for key in ["passed", "finite", "quota_complete", "domain_passed"]:
        quality[key] = as_bool(quality[key])
    quality = audit_quotas(out, quality)
    quality.to_csv(out / "accepted_quality_with_quota_audit.csv", index=False)
    pairs = paired_effects(metrics, quality)
    pairs.to_csv(out / "paired_covariance_loss_effects.csv", index=False)
    candidates = candidate_assessments(metrics, quality, protocol["seeds"])
    candidates.to_csv(out / "controlled_candidate_assessment.csv", index=False)
    group_keys = ["fold", "policy", "role", "synthetic_weight", "kind"]
    summary = metrics.groupby(group_keys).agg(
        n_seeds=("seed", "nunique"), rmse_all_mean=("rmse_all", "mean"), rmse_all_std=("rmse_all", "std"),
        rmse_pollution_mean=("rmse_pollution", "mean"), rmse_pollution_std=("rmse_pollution", "std"),
        mean_score=("score", "mean"), all_prediction_guards=("prediction_guard", "all")).reset_index()
    summary.to_csv(out / "three_seed_full_environment_summary.csv", index=False)
    preprocess = {name: read_json(out / f"fold_{name}" / "fold_preprocessing.json") for name in protocol["folds"]}
    losses = []
    for loss_path in out.glob("fold_*/seed_*/*/*/training_losses.csv"):
        loss = pd.read_csv(loss_path)
        losses.append(dict(path=str(loss_path), peak_loss_max=float(loss.peak.max())))
    peak_loss_max = max((r["peak_loss_max"] for r in losses), default=None)
    (out / "figures").mkdir(exist_ok=True)
    configure_plotting()
    figures = rmse_figures(out, metrics, protocol)
    figures.append(physics_figure(out, quality))
    eligible = candidates[candidates.eligible_controlled_candidate]
    lines = ["# 完整环境变量 GAN：三种子与历史前向验证实验报告", "",
             f"本轮完成 {len(quality)} 组 GAN 实际接受生成集、{len(metrics)} 次预测器拟合。主验证扩充比例固定为 {protocol['ratio']:.0%}，比较逆频数配额、限额逆频数配额和样本权重 1 / 0.25；两个历史折预先固定为 capped_inverse / 0.25。三个种子全部保留。",
             f"主验证有 {len(eligible)} 个‘有协方差损失’配置同时满足三种子物理验收、完整配额、预测退化护栏及平均验证综合分数 < 1。此条件只标记可继续研究的受控候选，不构成部署结论。", "",
             "18 个原始变量由条件 LSTM GAN 联合生成，WS、DI、RI 从生成变量计算；预测器使用同一组 20 个环境输入。真实数据、真实重采样、无协方差损失 GAN、有协方差损失 GAN 使用相同真实训练端点、预测器参数及时间划分。", "",
             "## 原触发规则与强制扩充分支", "",
             "|折|训练截止|验证截止|训练端点数|B|原规则输出|", "|---|---|---|---:|---:|---|"]
    for name, prep in preprocess.items():
        lines.append(f"|{name}|{prep['train_end']}|{prep['validation_end']}|{prep['n_eligible']}|{prep['clustering']['B']:.4f}|{prep['original_trigger_output']}|")
    lines += ["", "B < 0.6 才触发交底书扩充。各折原规则是否触发由上表单独记录；B 未触发时，无扩充对照对应原规则输出。B 触发时，无扩充仅作为共同对照，不能代替原规则的实际扩充分支。另设强制扩充分支研究生成方法。全环境输入、条件 GAN、WGAN-GP、硬边界、限额配额均是明确记录的方法扩展，不能称为交底书逐字复现。", "",
              "## 主验证的预测效果", "",
              "下表为已有拟合结果的种子均值，具体种子数见表；失败不补值。每个配额与权重下的 GAN 结果应与相同模型真实数据基线及真实重采样比较。污染日由真实浓度 > 75 定义。",
              "", "|配额|样本权重|模型|角色|全体 RMSE|污染日 RMSE|种子数|", "|---|---:|---|---|---:|---:|---:|"]
    for r in summary[summary.fold == "main"].itertuples():
        lines.append(f"|{r.policy}|{r.synthetic_weight:g}|{r.kind.upper()}|{ROLE_NAMES[r.role]}|{r.rmse_all_mean:.3f}|{r.rmse_pollution_mean:.3f}|{r.n_seeds}|")
    lines += ["", "## 实际生成集物理与配额验收", "",
              "物理验收在最终实际接受生成集上计算，包含 DI 相关 ≤ 0、RI 代理相关 ≥ 0、峰值零超限、类别匹配、有限性、变量域及 WS/DI/RI 恒等式。总量正确还需逐类配额日志完全一致。失败组全部保留，不能因预测较好晋升候选。", "",
              "|折|种子|配额|协方差损失|实际/请求|逐类配额|DI 相关|RI 相关|峰值超限率|物理通过|", "|---|---:|---|---|---:|---|---:|---:|---:|---|"]
    for r in quality.sort_values(["fold", "policy", "seed", "role"]).itertuples():
        lines.append(f"|{r.fold}|{int(r.seed)}|{r.policy}|{'有' if r.role == 'covariance' else '无'}|{r.quota_accepted_total}/{r.quota_requested_total}|{r.quota_log_matches}|{number(r.corr_pm_di,4)}|{number(r.corr_pm_ri_proxy,4)}|{number(r.peak_exceedance_rate,4)}|{r.passed}|")
    lines += ["", "## 协方差软损失的配对效果", "",
              "只在相同折、种子、配额、生成样本权重和预测器间相减：有协方差损失减无协方差损失；负值表示加入软损失后误差降低。两者共同使用硬峰值边界，所以该比较隔离的是 DI / RI 协方差软损失。", "",
              "|折|配额|权重|模型|配对数|全体 RMSE 差均值|污染日 RMSE 差均值|", "|---|---|---:|---|---:|---:|---:|"]
    for keys, group in pairs.groupby(["fold", "policy", "synthetic_weight", "kind"]):
        fold, policy, weight, kind = keys
        lines.append(f"|{fold}|{policy}|{weight:g}|{kind.upper()}|{len(group)}|{number(group.delta_rmse_all.mean())}|{number(group.delta_rmse_pollution.mean())}|")
    lines += ["", f"训练日志已读取 {len(losses)} 个生成器；峰值软损失最大记录值为 {number(peak_loss_max,8)}。共享可微硬峰值边界使峰值软惩罚恒零，不能将本轮预测变化归因于峰值软损失的贡献。RI = NO₂ + MDA8 仍是代理量；总体相关符号符合先验并不证实逐日化学因果机制。", "",
              "## 候选判定与历史诊断", "",
              "|主配额|权重|模型|平均综合分数|全物理护栏|全预测护栏|可继续研究候选|", "|---|---:|---|---:|---|---|---|"]
    for r in candidates.itertuples():
        lines.append(f"|{r.policy}|{r.synthetic_weight:g}|{r.kind.upper()}|{r.mean_score:.4f}|{r.all_physics_guards}|{r.all_prediction_guards}|{r.eligible_controlled_candidate}|")
    lines += ["", "预测护栏要求每个种子的整体 RMSE 不超过对应真实基线 5%，两个预固定时间半段分别不超过 10%；综合分数为最多六项可计算误差比的平均。满足护栏不等于整体误差必然改善。", "",
              "历史折独立拟合特征选择、AP、归一化、GAN 和预测器，固定 capped_inverse / 0.25 后不根据主验证结果更改。它们用于检查跨年份稳定性，不能因某个历史年份效果较好就替代三种子整体结论。", "",
              "|历史折|模型|角色|全体 RMSE|污染日 RMSE|种子数|", "|---|---|---|---:|---:|---:|"]
    for r in summary[summary.fold != "main"].itertuples():
        lines.append(f"|{r.fold}|{r.kind.upper()}|{ROLE_NAMES[r.role]}|{r.rmse_all_mean:.3f}|{r.rmse_pollution_mean:.3f}|{r.n_seeds}|")
    lines += ["", "## 解释范围", "",
              "本轮未评估 2023-09 以后的既有测试期。主验证与历史年份已被用于前期诊断，因此全部结果属于给定最终数据上的验证诊断，不是独立盲测。最终数据上游 CTGAN 插补的拟合范围未知，本轮时间隔离不能消除这一数据来源限制。种子间标准差也不等于独立数据泛化置信区间。", "",
              "无协方差损失 GAN 仍共享变量域、代数恒等式与峰值硬界，不能称为完全没有物理约束的 GAN。SVR 在真实数据基线上结果确定性，三个种子相同不会增加独立验证数据。", "",
              "完整明细见 validation_metrics.csv、accepted_quality_with_quota_audit.csv、paired_covariance_loss_effects.csv、controlled_candidate_assessment.csv、three_seed_full_environment_summary.csv；各训练折的预处理、配额和失败组均保留。", ""]
    for path in figures:
        lines += [f"![{path.stem}]({path.as_posix()})", ""]
    report = out / "完整环境GAN实验报告.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    write_json(out / "full_environment_report_complete.json", dict(completed=True,
               validation_rows=len(metrics), accepted_sets=len(quality), paired_rows=len(pairs),
               eligible_controlled_candidates=len(eligible), training_logs_checked=len(losses),
               peak_loss_max=peak_loss_max, no_new_fitting=True, no_test_evaluation=True,
               report=str(report), figures=[str(x) for x in figures]))
    print(str(report))


if __name__ == "__main__":
    main()
