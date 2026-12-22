"""Historical forward validation of feature and training-history choices.

Every fold refits feature selection and predictor on its past only. This checks
real-data predictors; previously trained GANs are deliberately not reused here.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
import shutil
import time

import optimize_experiment as opt
import run_experiment as ex
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT/"outputs"/"rolling_diagnosis_20261013")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out/"protocol_before_fitting.json").exists():
        raise FileExistsError("Use a fresh directory.")
    started = time.time()
    cfg = opt.read_json(ROOT/"configs"/"controlled_stable_pilot.json")
    folds = [("2019-02-28", "2020-02-29"), ("2020-02-29", "2021-02-28"), ("2021-02-28", "2022-02-28")]
    ex.dump_json(out/"protocol_before_fitting.json", dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        folds=folds, seeds=[42,2026,3407], histories=["all_past", "recent_3_years"],
        feature_sets=["patent_selected", "all_environment"], task="same_day", augmentation=False,
        predictor_parameters="Fixed original predictor parameters, no calendar", feature_selection="Refit on each fold and training history only",
        goal="Check predictor information loss and temporal robustness before attributing changes to GAN physical losses",
        no_test_evaluation=True, limitations=["Historical folds are diagnostic, not fresh independent data.",
            "Full environmental features and recent history are explicit extensions to the patent selection procedure.",
            "Upstream CTGAN fitting scope of the supplied final data is unknown."]))
    snapshot = out/"code_snapshot"
    snapshot.mkdir()
    for name in ["rolling_baseline_diagnosis.py", "run_experiment.py", "optimize_experiment.py"]:
        shutil.copyfile(ROOT/name, snapshot/name)
    frame = pd.read_csv(ROOT/"outputs"/"controlled_stable_pilot"/"processed_data.csv", parse_dates=["date"], float_precision="round_trip")
    frame = frame[frame.date <= pd.Timestamp("2022-02-28")].copy()
    candidates = [c for c in frame.columns if c not in {"Date", "date", "PM25", "anomaly_score"}]
    rows, prediction_frames, selections = [], [], []
    for fold, (train_end, validation_end) in enumerate(folds, 1):
        validation = frame[(frame.date > pd.Timestamp(train_end)) & (frame.date <= pd.Timestamp(validation_end))]
        for history in ["all_past", "recent_3_years"]:
            train = frame[frame.date <= pd.Timestamp(train_end)]
            if history == "recent_3_years":
                start = pd.Timestamp(train_end)-pd.DateOffset(years=3)+pd.Timedelta(days=1)
                train = train[train.date >= start]
            selected, info = ex.fit_feature_selection(train, cfg)
            ex.dump_json(out/f"feature_selection_fold_{fold}_{history}.json", info)
            for feature_set in ["patent_selected", "all_environment"]:
                columns = selected if feature_set == "patent_selected" else candidates
                selections.append(dict(fold=fold, history=history, feature_set=feature_set,
                    n_train=len(train), train_start=str(train.date.min().date()), train_end=train_end,
                    n_validation=len(validation), validation_end=validation_end, features=columns))
                for kind in ["rf", "hgb", "svr"]:
                    spec = opt.model_grid(kind, "same_day")[0]
                    for seed in [42,2026,3407]:
                        model = opt.make_model(spec, seed).fit(train[columns].to_numpy(float), train.PM25.to_numpy())
                        prediction = model.predict(validation[columns].to_numpy(float))
                        rows.append(dict(fold=fold, history=history, feature_set=feature_set, kind=kind, seed=seed,
                            n_train=len(train), n_features=len(columns), **ex.metrics(validation.PM25.to_numpy(), prediction)))
                        prediction_frames.append(pd.DataFrame(dict(fold=fold, history=history, feature_set=feature_set,
                            kind=kind, seed=seed, date=validation.date.to_numpy(), observed_pm25=validation.PM25.to_numpy(),
                            predicted_pm25=prediction)))
                pd.DataFrame(rows).to_csv(out/"fold_metrics.csv", index=False)
                print(f"fold={fold} history={history} features={feature_set} predictors_complete={len(rows)}", flush=True)
    ex.dump_json(out/"fold_training_audit.json", selections)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(out/"rolling_predictions.csv", index=False)
    pooled = []
    for (history, feature_set, kind, seed), group in predictions.groupby(["history","feature_set","kind","seed"]):
        pooled.append(dict(history=history, feature_set=feature_set, kind=kind, seed=seed,
            **ex.metrics(group.observed_pm25.to_numpy(), group.predicted_pm25.to_numpy())))
    pd.DataFrame(pooled).to_csv(out/"pooled_rolling_metrics.csv", index=False)
    summary = pd.DataFrame(pooled).groupby(["history","feature_set","kind"])[["rmse_all","rmse_pollution"]].mean().reset_index()
    fold_data = pd.DataFrame(rows)
    summary_rows = []
    for r in summary.to_dict("records"):
        reference = summary[(summary.history=="all_past") & (summary.feature_set=="patent_selected") & (summary.kind==r["kind"])].iloc[0]
        r.update(delta_all_percent=100*(r["rmse_all"]/reference.rmse_all-1),
                 delta_pollution_percent=100*(r["rmse_pollution"]/reference.rmse_pollution-1))
        ratios = []
        for fold in [1,2,3]:
            current = fold_data[(fold_data.fold==fold)&(fold_data.history==r["history"])&(fold_data.feature_set==r["feature_set"])&(fold_data.kind==r["kind"])]
            baseline = fold_data[(fold_data.fold==fold)&(fold_data.history=="all_past")&(fold_data.feature_set=="patent_selected")&(fold_data.kind==r["kind"])]
            ratios.append(current.rmse_all.mean()/baseline.rmse_all.mean())
        r.update(worst_fold_all_ratio=max(ratios), improved_all_folds=all(v<1 for v in ratios))
        summary_rows.append(r)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out/"rolling_summary.csv", index=False)
    lines = ["# 历史时间滚动验证：真实数据预测器诊断", "",
        "本轮共 108 次拟合，三个前向年度验证区间为 2019-03～2020-02、2020-03～2021-02、2021-03～2022-02。每个区间重新拟合训练期特征选择、SVR 标准化和预测器，训练不含当前验证年份。",
        "比较全部历史与最近三年训练，以及交底书相关/VIF筛选与全部可用环境特征。全部环境特征保留 DI 和 RI 代理量，不包括当天 PM2.5、anomaly_score、日期编码；使用固定的原预测器参数，不加日历。",
        "本轮仅验证真实数据基线，没有用包含这些验证年份的旧 GAN 参与实验，也没有评估既有测试期。全特征与三年训练窗口是明确的方法扩展。", "",
        "|训练历史|特征|模型|合并年度 RMSE|污染日 RMSE|全体误差变化|污染误差变化|最差年度全体误差比|", "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in summary.to_dict("records"):
        lines.append(f"|{r['history']}|{r['feature_set']}|{r['kind'].upper()}|{r['rmse_all']:.3f}|{r['rmse_pollution']:.3f}|{r['delta_all_percent']:+.2f}%|{r['delta_pollution_percent']:+.2f}%|{r['worst_fold_all_ratio']:.3f}|")
    lines += ["", "百分比在相同模型下相对‘全部历史＋交底书筛选’计算。RMSE先将三个年度预测拼接计算，再对三个种子取平均，避免直接平均不同年度RMSE。",
        "若全环境特征提升稳定，说明原线性相关/VIF筛选可能损失预测信息；这属于预测器改进，不能归因于 GAN 或物理损失。若三年窗口表现不稳定，则不能仅凭近年均值下降就删除历史样本。",
        "最终数据的上游 CTGAN 插补拟合范围未知；历史滚动验证仍是给定最终数据上的诊断，不能消除这一来源限制。SVR 本身确定性，三个种子的相同结果不代表三次独立数据验证。",
        "", "详细记录：fold_training_audit.json、feature_selection_fold_*.json、fold_metrics.csv、rolling_predictions.csv、pooled_rolling_metrics.csv、rolling_summary.csv。", ""]
    (out/"历史滚动验证报告.md").write_text("\n".join(lines), encoding="utf-8")
    ex.dump_json(out/"rolling_complete.json", dict(completed=True, predictor_fits=len(rows),
        elapsed_seconds=time.time()-started, no_test_evaluation=True, no_gan_evaluation=True))
    print(f"rolling_diagnosis_complete fits={len(rows)} elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
