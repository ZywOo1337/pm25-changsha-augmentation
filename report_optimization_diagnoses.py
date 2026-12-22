"""Summarize completed diagnostics and preserve a reproducible real-data baseline."""
from __future__ import annotations

from pathlib import Path
import json
import argparse

import optimize_experiment as opt
import run_experiment as ex
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--round4",type=Path,default=ROOT/"outputs"/"optimization_20261013_round4_completed")
    parser.add_argument("--rolling",type=Path,default=ROOT/"outputs"/"rolling_diagnosis_20261013")
    parser.add_argument("--followup",type=Path,default=ROOT/"outputs"/"fixed_followup_20261013")
    parser.add_argument("--report",type=Path,default=ROOT/"本轮优化结论与下一轮路线.md")
    parser.add_argument("--figures-only",action="store_true")
    args=parser.parse_args()
    round4=args.round4.resolve()
    rolling=args.rolling.resolve()
    follow=args.followup.resolve()
    for path in [round4/"round4_complete.json",rolling/"rolling_complete.json",follow/"fixed_followup_complete.json"]:
        if not path.exists():
            raise RuntimeError(f"Incomplete experiment: {path}")
    historic=pd.read_csv(rolling/"rolling_summary.csv")
    future=pd.read_csv(follow/"real_feature_validation.csv")
    before=pd.read_csv(round4/"actual_augmentation_physics.csv")
    after=pd.read_csv(follow/"peak_rejection_physics.csv")
    pictures=follow/"figures"
    pictures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    baseline=historic[historic.history=="all_past"].set_index(["kind","feature_set"])
    for ax,metric,title in zip(axes,["rmse_all","rmse_pollution"],["All days", "Pollution days (PM2.5 > 75)"]):
        for shift,feature,color,label in [(-.18,"patent_selected","#576f98","Patent-selected inputs"),(.18,"all_environment","#158875","All environmental inputs")]:
            rows=baseline.xs(feature,level="feature_set").reindex(["rf","hgb","svr"])
            ax.bar(np.arange(3)+shift,rows[metric],width=.36,color=color,label=label)
        ax.set_xticks(np.arange(3),["RF","HGB","SVR"])
        ax.set_title(title)
        ax.set_ylabel("Pooled forward-validation RMSE (ug/m3)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=2,
        title="Three historical forward folds, 2019-03 to 2022-02",title_fontsize=10)
    fig.savefig(pictures/"historical_environment_comparison.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for shift,data,role,color,label in [(-.25,before,"quota_unconstrained","#a85655","No soft constraints"),
        (0,before,"quota_full","#576f98","Full soft constraints"),(.25,after,"quota_full","#158875","Full + peak rejection")]:
        subset=data[data.role==role].set_index("seed").reindex([42,2026,3407])
        axes[0].bar(np.arange(3)+shift,subset.corr_pm_ri_proxy,width=.25,color=color,label=label)
        axes[1].bar(np.arange(3)+shift,subset.peak_exceedance_rate*100,width=.25,color=color)
    axes[0].axhline(0,color="black",ls="--",lw=.8)
    axes[0].set_ylabel("Correlation: PM2.5 vs RI proxy")
    axes[1].set_ylabel("Historical-peak exceedance (%)")
    for ax in axes:
        ax.set_xticks(np.arange(3),["Seed 42","Seed 2026","Seed 3407"])
        ax.set_title("Actual generated set, fixed inverse quotas")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=3,fontsize=9)
    fig.savefig(pictures/"quota_physics_tradeoff.png",dpi=180)
    plt.close(fig)
    if args.figures_only:
        print("Figures updated without refitting predictors.",flush=True)
        return
    # Save one concrete candidate; compare its predictions with the completed run.
    parent=opt.Experiment(ROOT/"outputs"/"controlled_stable_pilot",follow)
    protocol=opt.read_json(follow/"protocol_before_fitting.json")
    names=protocol["full_feature_names"]
    spec=opt.model_grid("hgb","same_day")[0]
    model=opt.make_model(spec,42).fit(parent.data.iloc[parent.train_ids][names].to_numpy(float),parent.y_train)
    predictions=model.predict(parent.data.iloc[parent.val_ids][names].to_numpy(float))
    saved=pd.read_csv(follow/"real_feature_predictions.csv",float_precision="round_trip")
    saved=saved[(saved.seed==42)&(saved.kind=="hgb")&(saved.feature_set=="all_environment")]
    maximum_difference=float(np.max(np.abs(predictions-saved.predicted_pm25.to_numpy())))
    if maximum_difference>1e-10:
        raise AssertionError(f"Reproducibility difference: {maximum_difference}")
    candidate=follow/"candidate_real_baseline"
    candidate.mkdir(exist_ok=True)
    joblib.dump(dict(model=model,features=names,task="same_day",DI="BLH*hypot(U10,V10)",RI_proxy="NO2+MDA8"),candidate/"hgb_all_environment.joblib")
    ex.dump_json(candidate/"audit.json",dict(predictor_spec=spec,features=names,seed=42,train_end="2022-02-28",
        n_train=len(parent.train_ids),validation_metrics=ex.metrics(parent.y_val,predictions),
        max_prediction_difference_from_completed_experiment=maximum_difference,
        candidate_status="Diagnostic candidate, not a newly blind-tested final model",augmentation=False))
    late=future.groupby(["kind","feature_set"])[["rmse_all","rmse_pollution"]].mean()
    lines=["# 本轮优化结论与下一轮路线","",
        "本轮已完成 6 个新生成器、三种子固定对照、三个历史前向验证年度，共 270 次实验预测器拟合；另复核并封存一个全环境 HGB 真实数据基线。17 项核心检查通过。全部新实验未评估既有测试期。","",
        "当前最明确的优化方向是保留完整环境信息。原筛选只剩 NO2、SLP、U500、DI 和 RI_proxy；所有环境变量回归在三个历史验证年度都降低了 RF/HGB/SVR 的整体 RMSE，后期验证也有同方向改善。这个收益属于特征输入改进，不能归功于物理损失。","",
        "|模型|三个历史年度整体 RMSE 变化|历史污染日变化|后期验证整体变化|后期污染日变化|","|---|---:|---:|---:|---:|"]
    for kind in ["rf","hgb","svr"]:
        row=historic[(historic.history=="all_past")&(historic.feature_set=="all_environment")&(historic.kind==kind)].iloc[0]
        a=late.loc[kind,"patent_selected"];b=late.loc[kind,"all_environment"]
        lines.append(f"|{kind.upper()}|{row.delta_all_percent:+.2f}%|{row.delta_pollution_percent:+.2f}%|{100*(b.rmse_all/a.rmse_all-1):+.2f}%|{100*(b.rmse_pollution/a.rmse_pollution-1):+.2f}%|")
    lines += ["","历史年度为 2019-03～2022-02 三个不重叠年度，每折重新拟合预处理与预测器；后期验证为 2022-03～2023-08。保留全部历史总体优于截短为最近三年，尚无理由直接删除较早数据。","",
        "## 物理化学约束发现","",
        "按最终 5% 原逆频率整数配额对真实训练终点重新加权，PM–RI_proxy 相关从自然分布 +0.060 变为 −0.159。最稀有类只有 3 个真实样本，却占 44/128=34.4% 的生成配额；加权有效样本量约 24.9。这个数量是抽样分布的诊断，不是新独立样本数。","",
        "让训练类别概率与生成配额一致后，有软约束的三个种子都将未做峰值拒绝时的 RI 相关方向推向正值；相同采样的无软约束三个种子均为负值，说明损失确实影响了生成分布。","",
        "但软峰值损失仍允许超限。加入峰值拒绝验收后，三种子均完成配额、超限率归零，只有 2/3 同时通过最终 RI 方向验收；种子 42 的相关为 −0.0388。全体预测误差也未稳定优于不扩充，所以本轮没有可提升为正式结论的 GAN 候选。不能以符号通过替代预测验证。","",
        "## 应怎样继续优化","",
        "1. 原路线基线继续保留。当前 B≈0.793≥0.6，原触发规则应不扩充；单独保留强制扩充研究分支，所有全特征、配额和硬验收扩展明确记录。",
        "2. 联合生成器覆盖完整环境输入。先生成 PM2.5、NO2、MDA8 与所有可用原始气象量，再由风分量和 BLH 计算 WS、DI，由 NO2+MDA8 计算 RI_proxy。当前生成器缺少部分全特征输入，不能把真实气象行补到合成终点上冒充完整联合生成。",
        "3. 峰值上界在生成过程内保证，并保留物理化学软损失；类别训练采样继续匹配最终配额。损失、类匹配和硬验收共同决定最终接受分布，需要在接受样本上重新检查 DI/RI，不只检查未经拒绝的池。",
        "4. 对逆频率的极小类放大做单因素对照。保留原逆频率方案，同时对照预先固定的每类数量上限；不随验证效果不断改上限。目标是减少 3 条历史支撑 44 条生成样本造成的过度集中。",
        "5. 在每个历史时间折内重新拟合筛选、缩放、AP 与生成器，再比较不扩充、真实重复、无软损失、完整软损失。使用共同预测器、相同配额和权重，才可把差异解释为损失贡献。旧 GAN 不可直接用于早于其训练截止的滚动验证。",
        "这些是由本轮证据确定的下一阶段路线，尚未完成全变量生成器的滚动确认；不把计划写成已获得的实验结论。RI 的臭氧统计口径与给定最终数据的上游 CTGAN 范围限制继续保留。","",
        "## 已保存的材料","",
        f"- [第四轮三种子固定对照]({(round4/'第四轮配额一致性实验报告.md').as_posix()})",
        f"- [历史滚动验证]({(rolling/'历史滚动验证报告.md').as_posix()})",
        f"- [全特征与峰值拒绝后续实验]({(follow/'固定后续实验报告.md').as_posix()})",
        f"- [全环境 HGB 候选模型]({(candidate/'hgb_all_environment.joblib').as_posix()})",
        f"- [候选配置与复现检查]({(candidate/'audit.json').as_posix()})","",
        f"![历史滚动验证环境输入对比]({(pictures/'historical_environment_comparison.png').as_posix()})","",
        f"![配额一致训练与最终物理验收]({(pictures/'quota_physics_tradeoff.png').as_posix()})",""]
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text("\n".join(lines),encoding="utf-8")
    ex.dump_json(follow/"summary_report_complete.json",dict(completed=True,comparison_fits=270,
        additional_candidate_reproduction_fit=1,core_checks=17,candidate_prediction_max_difference=maximum_difference,
        no_test_evaluation=True))
    print(f"Summary and candidate saved; maximum reproduction difference={maximum_difference}",flush=True)


if __name__=="__main__":
    main()
