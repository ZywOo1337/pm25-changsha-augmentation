"""Single-factor reconstruction and training-checkpoint study with fixed physics.

Three chronological folds use the SAME original inverse quota and predictor
settings. A separate three-seed cap-quota rescue diagnoses the previous failure.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timezone,timedelta
import hashlib
from pathlib import Path
import shutil

import gan_checkpoint_control as control
import full_environment_gan as joint
import run_full_environment_gan as previous
import run_experiment as ex
import optimize_experiment as opt
import numpy as np
import pandas as pd
import torch
import joblib

ROOT=Path(__file__).resolve().parent
SEEDS=[42,2026,3407]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"gan_checkpoint_reconstruction_20261013")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg=opt.read_json(ROOT/"outputs"/"full_environment_gan_20261013"/"protocol_before_training.json")["protocol"]["generator_base_config"]
    cfg=dict(cfg,profile="fixed_physics_reconstruction_checkpoint",seeds=SEEDS,tasks=["same_day"])
    protocol=dict(seeds=SEEDS,folds=previous.FOLDS,ratio=.05,synthetic_weight=.25,
        main_and_historical_policy="patent_inverse",reconstruction_weights=[10.,2.],
        checkpoint_strategies=["final","training_selected"],checkpoint_epochs=control.CANDIDATE_EPOCHS,
        training_probe_A="256 per active class, privately seeded; scores accepted candidates after class matching, quota weighted",
        audit_probe_B="128 per active class, independent private seed; audit only, never reselect",
        selector_score="Fixed reconstruction coefficient 1 + moment coefficient 5; critic and prediction validation/test errors excluded",
        selector_guards="All active classes have matched candidates; finite/domain/peak and accepted-quota DI<=0 / RI_proxy>=0",
        no_qualified_checkpoint="Record explicit selection failure; final model remains a diagnostic arm, no fallback",
        rescue=dict(fold="main",policy="capped_inverse",reconstruction_weight=10.,seeds=SEEDS),
        physics_weight=.2,moment_weight=5.,shared_peak_bound=True,
        fixed_predictors="All20 environment RF/HGB/SVR, original parameters, no calendar",
        generator_base_config=cfg,expected_new_generators=21,maximum_prediction_fits=189,
        source_sha256=hashlib.sha256((ROOT/"data"/"supplied_data.csv").read_bytes()).hexdigest(),
        no_test_evaluation=True,forced_augmentation_for_diagnosis=True,
        limitations=["Training probes are not independent data validation",
            "Only reconstruction/checkpoint effects are tested; DI/RI training coefficient remains fixed",
            "MDA8 is RI proxy, covariance prior is not proven daily chemistry",
            "Existing validation dates/folds were previously explored; no blind-test claim",
            "Source final CTGAN fit scope remains unknown; original B trigger baseline retained"])
    frozen=out/"protocol_before_training.json"
    if frozen.exists():
        if not args.resume:
            raise FileExistsError("Use a fresh directory or --resume with frozen settings.")
        if opt.read_json(frozen)["protocol"]!=protocol:
            raise RuntimeError("Frozen experiment settings changed.")
    else:
        ex.dump_json(frozen,dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol=protocol))
    snapshot=out/"code_snapshot"
    if not snapshot.exists():
        snapshot.mkdir()
        for name in ["run_gan_checkpoint_reconstruction.py","gan_checkpoint_control.py","run_full_environment_gan.py",
                     "full_environment_gan.py","run_experiment.py","physics.py","optimization_utils.py","optimize_experiment.py"]:
            shutil.copyfile(ROOT/name,snapshot/name)
        ex.dump_json(out/"code_sha256.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.iterdir()})
    rows=pd.read_csv(out/"validation_metrics.csv").to_dict("records") if (out/"validation_metrics.csv").exists() else []
    qualities=pd.read_csv(out/"accepted_quality.csv").replace({np.nan:None}).to_dict("records") if (out/"accepted_quality.csv").exists() else []
    state_comparisons=[]
    def event(name,**values):
        record=dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),event=name,**values)
        with (out/"progress.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(__import__("json").dumps(record,ensure_ascii=False)+"\n")
        print(name+" "+__import__("json").dumps(values,ensure_ascii=False),flush=True)
    def has(fold,seed,policy,role,recon,strategy,kind):
        return any(r["fold"]==fold and r["seed"]==seed and r["policy"]==policy and r["role"]==role and
            r["reconstruction_weight"]==recon and r["checkpoint_strategy"]==strategy and r["kind"]==kind for r in rows)
    def fit(fold,seed,policy,role,recon,strategy,epoch,frame=None):
        for kind in ["rf","hgb","svr"]:
            if has(fold.name,seed,policy,role,recon,strategy,kind):
                continue
            metric,prediction,model=fold.evaluate(kind,seed,frame,0. if frame is None else .25)
            row=dict(fold=fold.name,seed=seed,policy=policy,role=role,reconstruction_weight=recon,
                checkpoint_strategy=strategy,checkpoint_epoch=epoch,kind=kind,n_generated=0 if frame is None else len(frame),**metric)
            if role=="no_augmentation":
                row.update(score=1.,prediction_guard=True)
            else:
                reference=next(r for r in rows if r["fold"]==fold.name and r["seed"]==seed and r["role"]=="no_augmentation" and r["kind"]==kind)
                row.update(score=opt.validation_score(row,reference),prediction_guard=opt.passes_guard(row,reference))
            folder=fold.folder/f"seed_{seed}"/policy/("baseline" if role!="covariance_gan" else f"recon_{recon:g}")/strategy
            folder.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(dict(date=fold.validation.date.to_numpy(),observed_pm25=fold.yval,predicted_pm25=prediction)).to_csv(folder/f"predictions_{role}_{kind}.csv",index=False)
            if kind in ["svr","hgb"]:
                joblib.dump(dict(model=model,predictors=joint.PREDICTORS,task="same_day"),folder/f"predictor_{role}_{kind}.joblib")
            rows.append(row);pd.DataFrame(rows).to_csv(out/"validation_metrics.csv",index=False)
    data=pd.read_csv(ROOT/"data"/"supplied_data.csv",float_precision="round_trip")
    data["date"]=pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    data=ex.engineer(data[data.date<=pd.Timestamp("2023-08-31")].sort_values("date").reset_index(drop=True))
    for name in previous.FOLDS:
        event("fold_preparation_started",fold=name)
        fold=previous.Fold(name,data,cfg,out/f"fold_{name}",device)
        event("fold_prepared",fold=name,n_train=len(fold.ids),B=fold.cluster["B"],original_trigger=fold.cluster["expansion_triggered"])
        profiles=[("patent_inverse",10.),("patent_inverse",2.)]
        if name=="main":
            profiles.append(("capped_inverse",10.))
        total=round(len(fold.ids)*.05)
        for seed in SEEDS:
            fit(fold,seed,"none","no_augmentation",-1.,"none",-1)
            for policy in sorted(set(p for p,_ in profiles)):
                quotas=fold.quotas(policy,total)
                ex.dump_json(fold.folder/f"quota_{policy}.json",dict(total=total,quotas=quotas.tolist(),
                    eligible_counts=np.bincount(fold.labels).tolist(),real_distribution=fold.real_diagnostics(quotas)))
                fit(fold,seed,policy,"bootstrap",-1.,"none",-1,fold.bootstrap(quotas,seed))
            for policy,recon in profiles:
                quotas=fold.quotas(policy,total)
                folder=fold.folder/f"seed_{seed}"/policy/f"recon_{recon:g}"
                use_cfg=dict(fold.cfg,reconstruction_weight=recon,gan_class_probabilities=(quotas/quotas.sum()).tolist())
                if (folder/"training_complete.json").exists():
                    choice=opt.read_json(folder/"checkpoint_choice.json")
                    event("trained_checkpoint_set_reused",fold=name,seed=seed,policy=policy,reconstruction_weight=recon)
                else:
                    event("training_started",fold=name,seed=seed,policy=policy,reconstruction_weight=recon)
                    choice=control.train_with_checkpoints(fold,quotas,use_cfg,seed,folder)
                # Confirm probes do not accidentally change the R=10 baseline
                # optimization trajectory, using the previous main checkpoints.
                old=ROOT/"outputs"/"full_environment_gan_20261013"/"fold_main"/f"seed_{seed}"/policy/"covariance"/"model.pt"
                if name=="main" and recon==10. and old.exists():
                    past=torch.load(old,map_location="cpu",weights_only=True)["generator"]
                    now=torch.load(folder/"checkpoints"/"epoch_100.pt",map_location="cpu",weights_only=True)["generator"]
                    difference=max(float((past[k]-now[k]).abs().max()) for k in past)
                    state_comparisons.append(dict(seed=seed,policy=policy,max_final_generator_difference=difference))
                    pd.DataFrame(state_comparisons).to_csv(out/"legacy_training_trajectory_comparison.csv",index=False)
                    event("training_trajectory_compared",seed=seed,policy=policy,maximum_difference=difference)
                for strategy,epoch in [("final",100),("training_selected",choice["selected_epoch"])]:
                    output=folder/strategy;output.mkdir(parents=True,exist_ok=True)
                    base=dict(fold=name,seed=seed,policy=policy,reconstruction_weight=recon,
                        checkpoint_strategy=strategy,checkpoint_epoch=epoch)
                    if epoch is None:
                        q=dict(**base,passed=False,quota_complete=False,finite=False,n_generated=0,
                            reason="No A-qualified training checkpoint",selected_checkpoint_available=False)
                        ex.dump_json(output/"selection_failure.json",q)
                        frame=None
                    else:
                        g,loaded_cfg=control.load_checkpoint(folder/"checkpoints"/f"epoch_{epoch:03d}.pt",fold)
                        frame,completion=joint.generate_fixed_set(g,fold.mapping,fold.context,fold.ids,fold.labels,
                            fold.counts,quotas,fold.selected,fold.centers,fold.cluster,loaded_cfg,seed,device)
                        frame.to_csv(output/"synthetic.csv",index=False)
                        completion.to_csv(output/"quota_completion.csv",index=False)
                        q=dict(**base,**joint.accepted_physics(frame,fold.train,total),selected_checkpoint_available=True)
                        del g
                    qualities=[r for r in qualities if not (r["fold"]==name and r["seed"]==seed and r["policy"]==policy and
                        r["reconstruction_weight"]==recon and r["checkpoint_strategy"]==strategy)]
                    qualities.append(q);pd.DataFrame(qualities).to_csv(out/"accepted_quality.csv",index=False)
                    event("generation_complete",fold=name,seed=seed,policy=policy,reconstruction_weight=recon,
                        strategy=strategy,epoch=epoch,n_generated=q["n_generated"],physics_passed=q["passed"],quota_complete=q["quota_complete"])
                    if q["quota_complete"] and q.get("finite",False):
                        fit(fold,seed,policy,"covariance_gan",recon,strategy,epoch,frame)
                event("profile_complete",fold=name,seed=seed,policy=policy,reconstruction_weight=recon,validation_fits=len(rows))
        ex.dump_json(fold.folder/"fold_complete.json",dict(completed=True,seed_count=3,
            n_trainings=3*len(profiles),prediction_fits=sum(r["fold"]==name for r in rows)))
    ex.dump_json(out/"checkpoint_reconstruction_complete.json",dict(completed=True,new_generator_trainings=21,
        generator_sets=len(qualities),prediction_fits=len(rows),test_evaluations=0,seeds=SEEDS,
        no_covariance_coefficient_tuning=True,failed_selection_and_generation_retained=True))
    event("experiment_complete",prediction_fits=len(rows),generator_sets=len(qualities),test_evaluations=0)


if __name__=="__main__":
    main()
