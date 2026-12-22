"""Follow-up to the observed cap failure: inspect epochs before 40.

The primary 21-model experiment stays frozen. This is a separate training-only
selection diagnostic; all last-epoch weights are compared to that experiment.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone,timedelta
from pathlib import Path
import hashlib
import shutil

import gan_checkpoint_control as control
import full_environment_gan as joint
import run_full_environment_gan as suite
import optimize_experiment as opt
import run_experiment as ex
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent
DENSE_EPOCHS=[25,30,35,40,60,80,100]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch",type=Path,default=ROOT/"outputs"/"gan_checkpoint_reconstruction_20261013")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"dense_early_checkpoint_20261013")
    args=parser.parse_args();out=args.output.resolve();batch=args.batch.resolve()
    if not (batch/"checkpoint_reconstruction_complete.json").exists():
        raise RuntimeError("Finish the frozen primary experiment first.")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"protocol_before_training.json").exists():
        raise FileExistsError("Choose a fresh follow-up output directory.")
    torch.set_num_threads(4);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parent=opt.read_json(batch/"protocol_before_training.json")["protocol"]
    cfg=parent["generator_base_config"]
    ex.dump_json(out/"protocol_before_training.json",dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        reason="Main cap/recon10 seed2026 had zero A-qualified snapshots at40/60/80/100; inspect earlier adversarial checkpoints, without changing GAN training.",
        source_primary_batch=str(batch),seeds=parent["seeds"],fold="main",policy="capped_inverse",reconstruction_weight=10.,
        ratio=.05,synthetic_weight=.25,checkpoint_epochs=DENSE_EPOCHS,
        selector_and_A_B_banks_unchanged=True,minimum_adversarial_epochs=5,
        probe_A_selects_only=True,bank_B_cannot_reselect=True,no_test_evaluation=True,
        no_prediction_validation_used_for_checkpoint_selection=True,
        source_sha256=hashlib.sha256((ROOT/"data"/"supplied_data.csv").read_bytes()).hexdigest()))
    snapshot=out/"code_snapshot";snapshot.mkdir()
    for name in ["run_dense_early_checkpoint.py","gan_checkpoint_control.py","full_environment_gan.py","run_experiment.py","run_full_environment_gan.py"]:
        shutil.copyfile(ROOT/name,snapshot/name)
    # A run-specific, recorded candidate grid. The frozen primary process/module
    # and its four-candidate outputs are untouched.
    control.CANDIDATE_EPOCHS=list(DENSE_EPOCHS)
    data=pd.read_csv(ROOT/"data"/"supplied_data.csv",float_precision="round_trip")
    data["date"]=pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    data=ex.engineer(data[data.date<=pd.Timestamp("2023-08-31")].sort_values("date").reset_index(drop=True))
    fold=suite.Fold("main",data,cfg,out/"fold_main",device)
    total=round(len(fold.ids)*.05);quotas=fold.quotas("capped_inverse",total)
    ex.dump_json(out/"quota_capped_inverse.json",dict(total=total,quotas=quotas.tolist()))
    previous_quality=pd.read_csv(batch/"accepted_quality.csv")
    references=pd.read_csv(batch/"validation_metrics.csv",float_precision="round_trip")
    references=references[(references.fold=="main")&references.role.isin(["no_augmentation","bootstrap","covariance_gan"])]
    references=references[(references.policy=="none")|(references.policy=="capped_inverse")]
    references.to_csv(out/"primary_reference_metrics.csv",index=False)
    quality,metrics,trajectory=[],[],[]
    for seed in parent["seeds"]:
        folder=out/f"seed_{seed}"
        use_cfg=dict(fold.cfg,reconstruction_weight=10.,gan_class_probabilities=(quotas/quotas.sum()).tolist())
        print(f"dense_checkpoint_training_started seed={seed}",flush=True)
        choice=control.train_with_checkpoints(fold,quotas,use_cfg,seed,folder)
        old=torch.load(batch/"fold_main"/f"seed_{seed}"/"capped_inverse"/"recon_10"/"checkpoints"/"epoch_100.pt",map_location="cpu",weights_only=True)["generator"]
        new=torch.load(folder/"checkpoints"/"epoch_100.pt",map_location="cpu",weights_only=True)["generator"]
        difference=max(float((old[key]-new[key]).abs().max()) for key in old)
        trajectory.append(dict(seed=seed,maximum_last_epoch_parameter_difference=difference))
        epoch=choice["selected_epoch"]
        if epoch is None:
            row=dict(seed=seed,selected_epoch=None,n_generated=0,passed=False,quota_complete=False,
                reason="No qualified checkpoint even after adding25/30/35")
        else:
            g,loaded=control.load_checkpoint(folder/"checkpoints"/f"epoch_{epoch:03d}.pt",fold)
            frame,completion=joint.generate_fixed_set(g,fold.mapping,fold.context,fold.ids,fold.labels,fold.counts,
                quotas,fold.selected,fold.centers,fold.cluster,loaded,seed,device)
            frame.to_csv(folder/"synthetic_dense_selected.csv",index=False)
            completion.to_csv(folder/"quota_completion.csv",index=False)
            row=dict(seed=seed,selected_epoch=epoch,**joint.accepted_physics(frame,fold.train,total))
            if row["quota_complete"] and row["finite"]:
                for kind in ["rf","hgb","svr"]:
                    result,prediction,_=fold.evaluate(kind,seed,frame,.25)
                    baseline=references[(references.seed==seed)&(references.role=="no_augmentation")&(references.kind==kind)].iloc[0].to_dict()
                    metrics.append(dict(seed=seed,kind=kind,selected_epoch=epoch,
                        score=opt.validation_score(result,baseline),prediction_guard=opt.passes_guard(result,baseline),**result))
                    pd.DataFrame(dict(date=fold.validation.date.to_numpy(),observed_pm25=fold.yval,predicted_pm25=prediction)).to_csv(folder/f"predictions_dense_{kind}.csv",index=False)
            del g
        old_rows=previous_quality[(previous_quality.fold=="main")&(previous_quality.seed==seed)&(previous_quality.policy=="capped_inverse")]
        row.update(previous_final_quota_complete=bool(old_rows[old_rows.checkpoint_strategy=="final"].iloc[0].quota_complete),
            previous_sparse_selection_available=bool(old_rows[old_rows.checkpoint_strategy=="training_selected"].iloc[0].selected_checkpoint_available))
        quality.append(row)
        pd.DataFrame(quality).to_csv(out/"dense_selected_quality.csv",index=False)
        pd.DataFrame(metrics).to_csv(out/"dense_selected_validation.csv",index=False)
        print(f"dense_selected seed={seed} epoch={epoch} generated={row['n_generated']} passed={row['passed']}",flush=True)
    pd.DataFrame(trajectory).to_csv(out/"dense_training_trajectory_comparison.csv",index=False)
    lines=["# 40轮之前的检查点加密诊断","",
        "在原21模型实验结束后，针对限额配额R=10的失败独立运行三个种子。训练数学、物理系数、随机种子、A/B探针及评分不变，仅候选检查点增加25、30、35轮。所有候选至少包含5轮对抗训练。没有用预测验证/测试误差选检查点。","",
        "|种子|加密选择epoch|原最后配额完整|原稀疏选择存在|实际生成数|加密物理通过|","|---:|---:|---|---|---:|---|"]
    for r in quality:
        lines.append(f"|{r['seed']}|{r['selected_epoch']}|{r['previous_final_quota_complete']}|{r['previous_sparse_selection_available']}|{r['n_generated']}|{r['passed']}|")
    lines += ["",f"100轮参数与原实验的最大差异为{max(r['maximum_last_epoch_parameter_difference'] for r in trajectory):.8g}。加密探针若没找到合格模型，仍明确失败，不用最后轮替代成功。","",
        "该追踪是原始失败后的训练过程诊断。探针类覆盖不等于实际配额完整，也不等于预测提高；实际独立生成及预测全部另存。没有改写原21模型实验或宣称本轮又验证了有/无物理损失的贡献。",""]
    (out/"早期加密检查点报告.md").write_text("\n".join(lines),encoding="utf-8")
    ex.dump_json(out/"dense_checkpoint_complete.json",dict(completed=True,new_gans=3,prediction_fits=len(metrics),
        all_three_actual_physics_passed=all(r["passed"] for r in quality),no_test_evaluation=True,
        maximum_last_epoch_trajectory_difference=max(r["maximum_last_epoch_parameter_difference"] for r in trajectory)))


if __name__=="__main__":
    main()
