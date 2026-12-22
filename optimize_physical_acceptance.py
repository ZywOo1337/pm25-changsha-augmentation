"""Round 3: validate the actual resampled augmentation set before promotion.

All selection uses training generated-sample diagnostics and three-seed
validation scores. Prior test dates remain retrospective.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone,timedelta
import itertools
import json
from pathlib import Path
import hashlib
import shutil

import optimize_experiment as opt
import run_experiment as ex
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parent


def physics_acceptance(frame,train):
    if not len(frame):return {"passed":False,"reason":"empty generation"}
    q=ex.quality(frame,train,float(train.PM25.max()))
    ok=(q["corr_pm_di"] is not None and q["corr_pm_di"]<=0 and
        q["corr_pm_ri_proxy"] is not None and q["corr_pm_ri_proxy"]>=0 and
        q["peak_exceedance_rate"]==0 and q["class_mismatch_rate"]==0 and
        q["identity_DI_max_abs_error"]<=.01 and q["identity_RI_max_abs_error"]<=.001 and
        q["generated_pm_std"]>1e-6)
    return {"passed":bool(ok),**q}


def load_pool(parent,batch,role,seed,generator_name):
    name=generator_name if role=="selected_full" and seed==42 else "unconstrained" if role=="unconstrained" and seed==42 else f"replicate_{role}"
    frame=pd.read_csv(batch/"pools"/f"{name}_seed_{seed}.csv",float_precision="round_trip")
    if role!="bootstrap":frame[parent.full_names]=frame[parent.full_names].astype(np.float32)
    return frame


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch",type=Path,default=ROOT/"outputs"/"optimization_20261013_batch1")
    p.add_argument("--output",type=Path,default=ROOT/"outputs"/"optimization_20261013_round3")
    args=p.parse_args();out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if (out/"protocol_before_search.json").exists():raise FileExistsError("Round already exists. Use a new output directory.")
    torch.set_num_threads(4)
    source=ROOT/"outputs"/"controlled_stable_pilot"
    parent=opt.Experiment(source,out)
    specs=opt.read_json(args.batch/"predictor_specs.json")
    parent.predictor_specs={tuple(k.split(":")):v for k,v in specs.items()}
    previous=opt.read_json(args.batch/"frozen_choices.json")
    generator_name=previous["mechanism_configuration"]["generator"]
    ex.dump_json(out/"protocol_before_search.json",{"timestamp":datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "generator":generator_name+", existing three-seed training models","seeds":[42,2026,3407],
        "ratios":[.025,.05,.1,.2],"policies":opt.POLICIES,"synthetic_weights":[.25,.5,1.],
        "physical_acceptance":"Actual generated set must pass DI nonpositive correlation, RI_proxy nonnegative correlation, zero historical-peak exceedance, exact class matching, numerical identity tolerances, nonzero PM variance in every seed.",
        "selection":"Mean validation score across all seeds; all seeds must satisfy prediction and physics guards.",
        "test_is_retrospective":True,"test_used_to_select_parameters":False,
        "reason":"Inverse reweighting reversed RI correlation after otherwise conforming generator training.",
        "generator_parameters_unchanged":True})
    snapshot=out/"code_snapshot";snapshot.mkdir(exist_ok=True)
    for f in [Path(__file__),ROOT/"optimize_experiment.py",ROOT/"optimization_utils.py",ROOT/"run_experiment.py",ROOT/"physics.py"]:
        shutil.copyfile(f,snapshot/f.name)
    pools={(seed,role):load_pool(parent,args.batch,role,seed,generator_name) for seed,role in itertools.product([42,2026,3407],["selected_full","unconstrained","bootstrap"])}
    baselines=pd.read_csv(args.batch/"replication_validation.csv")
    refs={(seed,task,kind):baselines[(baselines.seed==seed)&(baselines.task==task)&(baselines.kind==kind)&(baselines.role=="no_augmentation")].iloc[0].to_dict()
        for seed,task,kind in itertools.product([42,2026,3407],parent.cfg["tasks"],parent.cfg["models"])}
    summary=[];search=[];acceptance=[]
    for task,kind in itertools.product(parent.cfg["tasks"],parent.cfg["models"]):
        summary.append(dict(task=task,kind=kind,ratio=0.,policy="none",synthetic_weight=0.,mean_score=1.,guard=True,physics_passed_all_seeds=True))
    for index,(ratio,policy) in enumerate(itertools.product([.025,.05,.1,.2],opt.POLICIES)):
        generated={}
        for seed in [42,2026,3407]:
            frame,quotas=parent.subsample(pools[seed,"selected_full"],ratio,policy,seed)
            generated[seed]=frame
            check=physics_acceptance(frame,parent.train)
            acceptance.append(dict(seed=seed,ratio=ratio,policy=policy,**check))
        physics_passed=all(r["passed"] for r in acceptance[-3:])
        pd.DataFrame(acceptance).to_csv(out/"actual_augmentation_physics.csv",index=False)
        if not physics_passed:
            parent.progress("round3_physics_rejected",ratio=ratio,policy=policy)
            continue
        for weight,task,kind in itertools.product([.25,.5,1.],parent.cfg["tasks"],parent.cfg["models"]):
            scores=[];guards=[]
            for seed in [42,2026,3407]:
                result,_=parent.evaluate(parent.predictor_specs[task,kind],task,generated[seed],weight,seed)
                reference=refs[seed,task,kind]
                score=opt.validation_score(result,reference);guard=opt.passes_guard(result,reference)
                scores.append(score);guards.append(guard)
                search.append(dict(seed=seed,task=task,kind=kind,ratio=ratio,policy=policy,synthetic_weight=weight,score=score,guard=guard,**result))
            summary.append(dict(task=task,kind=kind,ratio=ratio,policy=policy,synthetic_weight=weight,
                mean_score=float(np.mean(scores)),score_std=float(np.std(scores,ddof=1)),guard=all(guards),physics_passed_all_seeds=True))
        pd.DataFrame(search).to_csv(out/"three_seed_validation_search.csv",index=False)
        pd.DataFrame(summary).to_csv(out/"validation_configuration_summary.csv",index=False)
        leaders=[r for r in summary if r["guard"]]
        best=min(leaders,key=lambda r:r["mean_score"])
        parent.progress("round3_profile_complete",profile=index+1,total_profiles=16,ratio=ratio,policy=policy,best_score=best["mean_score"],best_task=best["task"],best_kind=best["kind"])
    choices=[]
    for task,kind in itertools.product(parent.cfg["tasks"],parent.cfg["models"]):
        candidates=[r for r in summary if r["task"]==task and r["kind"]==kind and r["guard"]]
        choices.append(min(candidates,key=lambda r:(r["mean_score"],r["ratio"],r["synthetic_weight"])))
    frozen={"timestamp":datetime.now(timezone(timedelta(hours=8))).isoformat(),"test_used_for_selection":False,
        "test_is_retrospective":True,"seeds":[42,2026,3407],"choices":choices,"predictor_specs":specs,
        "all_actual_generated_sets_pass_physics_before_selection":True,"generator":generator_name}
    ex.dump_json(out/"frozen_round3_choices.json",frozen)
    parent.progress("round3_choices_frozen",choices=[dict(task=r["task"],kind=r["kind"],ratio=r["ratio"],policy=r["policy"],weight=r["synthetic_weight"]) for r in choices])
    # No test rows are used before this point.
    data=pd.read_csv(source/"processed_data.csv",parse_dates=["date"],float_precision="round_trip")
    ids=np.flatnonzero(data.date.to_numpy()>np.datetime64(parent.cfg["validation_end"]))
    y=data.PM25.to_numpy()[ids]
    validation=[];tests=[];quality=[]
    for choice,seed,role in itertools.product(choices,[42,2026,3407],["no_augmentation","selected_full","unconstrained","bootstrap"]):
        task,kind=choice["task"],choice["kind"]
        spec=parent.predictor_specs[task,kind]
        frame=None
        if role!="no_augmentation" and choice["ratio"]>0:
            frame,quota=parent.subsample(pools[seed,role],choice["ratio"],choice["policy"],seed)
            folder=out/"replication"/f"seed_{seed}"/role;folder.mkdir(parents=True,exist_ok=True)
            frame.to_csv(folder/f"synthetic_{task}_{kind}.csv",index=False)
            quality.append(dict(seed=seed,role=role,task=task,kind=kind,ratio=choice["ratio"],policy=choice["policy"],**physics_acceptance(frame,parent.train)))
        result,model=parent.evaluate(spec,task,frame,choice["synthetic_weight"],seed)
        validation.append(dict(seed=seed,role=role,task=task,kind=kind,**result))
        prediction=model.predict(parent.features(task,spec["calendar"],ids,data=data))
        tests.append(dict(seed=seed,role=role,task=task,kind=kind,ratio=choice["ratio"] if role!="no_augmentation" else 0.,
            policy=choice["policy"] if role!="no_augmentation" else "none",synthetic_weight=choice["synthetic_weight"] if role!="no_augmentation" else 0.,**ex.metrics(y,prediction)))
        folder=out/"replication"/f"seed_{seed}"/role;folder.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({"date":data.date.iloc[ids].to_numpy(),"observed_pm25":y,"predicted_pm25":prediction}).to_csv(folder/f"predictions_{task}_{kind}.csv",index=False)
    pd.DataFrame(validation).to_csv(out/"selected_validation_metrics.csv",index=False)
    pd.DataFrame(tests).to_csv(out/"retrospective_test_metrics.csv",index=False)
    pd.DataFrame(quality).to_csv(out/"selected_physical_quality.csv",index=False)
    ex.dump_json(out/"round3_complete.json",{"completed":True,"validation_fits":len(search),"seeds":[42,2026,3407],
        "test_used_for_selection":False,"original_generator_parameters_unchanged":True,"all_seeds_retained":True})
    parent.progress("round3_complete",validation_fits=len(search),retrospective_rows=len(tests))


if __name__=="__main__":main()
