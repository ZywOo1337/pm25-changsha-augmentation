"""Paired full-variable GAN experiment and refitted historical forward folds.

Every setting is fixed before training. No test-period scoring is performed.
The original trigger baseline and explicit forced augmentation are kept separate.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import itertools
from pathlib import Path
import shutil
import time

import full_environment_gan as joint
import run_experiment as ex
import optimize_experiment as opt
from optimization_utils import allocate_with_caps, POLICIES
import numpy as np
import pandas as pd
import torch
import joblib

ROOT=Path(__file__).resolve().parent
SEEDS=[42,2026,3407]
FOLDS={"main":("2022-02-28","2023-08-31"),
       "historical_2020":("2020-02-29","2021-02-28"),
       "historical_2021":("2021-02-28","2022-02-28")}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def weighted_correlation(a,b,w):
    w=w/w.sum()
    a=a-np.dot(w,a);b=b-np.dot(w,b)
    return float(np.dot(w,a*b)/np.sqrt(np.dot(w,a*a)*np.dot(w,b*b)))


class Fold:
    def __init__(self,name,data,cfg,folder,device):
        self.name,self.folder,self.device=name,folder,device
        self.train_end,self.val_end=FOLDS[name]
        self.train=data[data.date<=pd.Timestamp(self.train_end)].reset_index(drop=True)
        self.validation=data[(data.date>pd.Timestamp(self.train_end))&(data.date<=pd.Timestamp(self.val_end))].reset_index(drop=True)
        self.selected,self.selection=ex.fit_feature_selection(self.train,cfg)
        self.labels_all,self.counts,self.centers,self.cluster=ex.cluster_training(self.train,self.selected,cfg)
        self.minimum=self.train[joint.FULL_NAMES].min().to_numpy()
        self.span=np.maximum(self.train[joint.FULL_NAMES].max().to_numpy()-self.minimum,1e-8)
        normalized=((self.train[joint.FULL_NAMES].to_numpy()-self.minimum)/self.span).astype(np.float32)
        self.context,self.primitive_real,self.ids=ex.construct_windows(normalized[:,:len(joint.PRIMITIVES)],cfg["window"])
        self.real=normalized[self.ids]
        self.labels=self.labels_all[self.ids]
        if len(np.bincount(self.labels))!=len(self.counts) or (np.bincount(self.labels)==0).any():
            raise RuntimeError("A cluster has no continuous training histories; preserve this failure.")
        self.mapping=joint.FullEnvironmentalMap(self.minimum,self.span,float(self.train.PM25.max())).to(device)
        self.cfg=dict(cfg,n_classes=len(self.counts),pm_minimum=float(self.minimum[0]),
            pm_span=float(self.span[0]),pm_maximum=float(self.train.PM25.max()))
        self.xtrain=self.train.iloc[self.ids][joint.PREDICTORS].to_numpy(float)
        self.ytrain=self.train.PM25.to_numpy()[self.ids]
        self.xval=self.validation[joint.PREDICTORS].to_numpy(float)
        self.yval=self.validation.PM25.to_numpy()
        self.first_half=self.validation.date.to_numpy()<=self.validation.date.iloc[(len(self.validation)-1)//2].to_datetime64()
        folder.mkdir(parents=True,exist_ok=True)
        ex.dump_json(folder/"fold_preprocessing.json",dict(train_end=self.train_end,validation_end=self.val_end,
            train_start=str(self.train.date.min().date()),n_train=len(self.train),n_eligible=len(self.ids),
            n_validation=len(self.validation),maximum=float(self.train.PM25.max()),
            full_minimum=self.minimum.tolist(),full_span=self.span.tolist(),
            primitives=joint.PRIMITIVES,predictors=joint.PREDICTORS,selection=self.selection,
            clustering=self.cluster,ap_uses_original_train_selected_features=True,
            original_trigger_output="augment" if self.cluster["expansion_triggered"] else "no_augmentation",
            forced_augmentation_branch=True,gan_maximum_endpoint_date=str(self.train.date.iloc[self.ids].max().date()),
            gan_maximum_context_date=str(self.train.date.iloc[self.ids[-1]-1].date())))
        self.centers.to_csv(folder/"cluster_centers.csv",index=False)
        pd.DataFrame(dict(endpoint_id=self.ids,date=self.train.date.iloc[self.ids].to_numpy(),cluster=self.labels)).to_csv(folder/"eligible_training_clusters.csv",index=False)

    def quotas(self,policy,total):
        return allocate_with_caps(self.counts,total,**POLICIES[policy])

    def real_diagnostics(self,quotas):
        rows=self.train.iloc[self.ids]
        result=[]
        for name,w in [("natural",np.ones(len(self.ids))),
                       ("final_quota",ex.generator_sampling_weights(self.labels,quotas))]:
            w=w/w.sum()
            result.append(dict(distribution=name,corr_pm_di=weighted_correlation(rows.PM25.to_numpy(),rows.DI.to_numpy(),w),
                corr_pm_ri_proxy=weighted_correlation(rows.PM25.to_numpy(),rows.RI_proxy.to_numpy(),w),
                weighted_pm_mean=float(w@rows.PM25.to_numpy()),effective_sample_size=float(1/np.square(w).sum())))
        return result

    def bootstrap(self,quotas,seed):
        rng=np.random.default_rng(seed+811)
        chosen=np.concatenate([rng.choice(np.flatnonzero(self.labels==c),size=q,replace=True) for c,q in enumerate(quotas) if q])
        frame=self.train.iloc[self.ids[chosen]][joint.FULL_NAMES].copy().reset_index(drop=True)
        frame["context_id"]=self.ids[chosen]
        frame["requested_cluster"]=self.labels[chosen]
        frame["assigned_cluster"]=self.labels[chosen]
        return frame

    def evaluate(self,kind,seed,frame=None,weight=0):
        spec=opt.model_grid(kind,"same_day")[0]
        x,y=self.xtrain,self.ytrain
        weights=np.ones(len(y))
        if frame is not None:
            if not set(joint.PREDICTORS)<=set(frame.columns):
                raise ValueError("Synthetic predictor columns are incomplete.")
            x=np.concatenate([x,frame[joint.PREDICTORS].to_numpy(float)])
            y=np.concatenate([y,frame.PM25.to_numpy(float)])
            weights=np.concatenate([weights,np.full(len(frame),weight)])
        model=opt.fit_weighted(opt.make_model(spec,seed),spec,x,y,weights)
        prediction=model.predict(self.xval)
        result=ex.metrics(self.yval,prediction)
        for name,mask in [("a",self.first_half),("b",~self.first_half)]:
            result.update({f"segment_{name}_{k}":v for k,v in ex.metrics(self.yval[mask],prediction[mask]).items()})
        return result,prediction,model


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=ROOT/"outputs"/"full_environment_gan_20261013")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--stage",choices=["main","historical","all"],default="all")
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    started=time.time()
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg=opt.read_json(ROOT/"configs"/"controlled_stable_pilot.json")
    cfg.update(peak_standardize=True,physics_weight=.2,peak_weight=.2,
        gan_class_balanced=True,profile="complete_environment_bounded_covariance")
    protocol=dict(seeds=SEEDS,folds=FOLDS,ratio=.05,
        main_policies=["patent_inverse","capped_inverse"],main_synthetic_weights=[1.,.25],
        historical_policies=["capped_inverse"],historical_synthetic_weights=[.25],
        roles=["no_augmentation","bootstrap","no_covariance","covariance"],
        primitive_names=joint.PRIMITIVES,predictor_names=joint.PREDICTORS,generator_base_config=cfg,
        predictor_parameters="Fixed original RF/HGB/SVR, no calendar; complete environmental inputs in all arms",
        source_csv_sha256=sha(ROOT/"data"/"supplied_data.csv"),
        new_gan_count_if_all_complete=24,expected_predictor_fits=189,
        no_test_evaluation=True,force_augmentation_for_mechanism=True,
        original_trigger_preserved_as_separate_baseline=True,
        shared_constraints="Nonnegativity, RH/TCC domains, exact WS/DI/RI algebra and differentiable PM bound 0..training max",
        paired_loss_interpretation="Only DI/RI soft covariance differences; common PM upper bound makes peak soft penalty zero",
        historical_parameters_fixed_before_main_results=True,
        limitations=["Explicit extension, not strict literal patent reproduction",
            "RI=NO2+MDA8 is a proxy, not independently established chemistry",
            "Covariance signs are population priors, not per-day causal guarantees",
            "Validation dates and historical folds previously used for diagnostics; no independent blind-test claim",
            "Upstream CTGAN fitting scope of supplied final data unknown"])
    frozen_path=out/"protocol_before_training.json"
    if frozen_path.exists():
        if not args.resume:
            raise FileExistsError("Use --resume for the frozen run or choose a fresh directory.")
        existing=opt.read_json(frozen_path)
        if existing["protocol"]!=protocol:
            raise RuntimeError("Frozen scientific parameters changed; use a new run.")
    else:
        ex.dump_json(frozen_path,dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),protocol=protocol))
    snapshot=out/"code_snapshot"
    if not snapshot.exists():
        snapshot.mkdir()
        for name in ["run_full_environment_gan.py","full_environment_gan.py","run_experiment.py","physics.py","optimization_utils.py","optimize_experiment.py"]:
            shutil.copyfile(ROOT/name,snapshot/name)
        ex.dump_json(out/"code_sha256.json",{x.name:sha(x) for x in snapshot.iterdir()})
    rows=pd.read_csv(out/"validation_metrics.csv").to_dict("records") if (out/"validation_metrics.csv").exists() else []
    qualities=pd.read_csv(out/"accepted_quality.csv").replace({np.nan:None}).to_dict("records") if (out/"accepted_quality.csv").exists() else []
    def event(name,**fields):
        print(name+" "+__import__("json").dumps(fields,ensure_ascii=False),flush=True)
        with (out/"progress.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(__import__("json").dumps(dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(),event=name,**fields),ensure_ascii=False)+"\n")
    def has(fold,seed,policy,role,weight,kind):
        return any(r["fold"]==fold and r["seed"]==seed and r["policy"]==policy and r["role"]==role and r["synthetic_weight"]==weight and r["kind"]==kind for r in rows)
    def fit(fold,seed,policy,role,weight,frame=None):
        for kind in ["rf","hgb","svr"]:
            if has(fold.name,seed,policy,role,weight,kind):
                continue
            result,prediction,model=fold.evaluate(kind,seed,frame,weight)
            row=dict(fold=fold.name,seed=seed,policy=policy,role=role,synthetic_weight=weight,kind=kind,
                n_generated=0 if frame is None else len(frame),**result)
            if role!="no_augmentation":
                ref=next(r for r in rows if r["fold"]==fold.name and r["seed"]==seed and r["role"]=="no_augmentation" and r["kind"]==kind)
                row.update(score=float(opt.validation_score(row,ref)),prediction_guard=bool(opt.passes_guard(row,ref)))
            else:
                row.update(score=1.,prediction_guard=True)
            folder=fold.folder/f"seed_{seed}"/policy/role/f"weight_{weight:g}"
            folder.mkdir(parents=True,exist_ok=True)
            pd.DataFrame(dict(date=fold.validation.date.to_numpy(),observed_pm25=fold.yval,predicted_pm25=prediction)).to_csv(folder/f"predictions_{kind}.csv",index=False)
            if kind=="hgb":
                joblib.dump(dict(model=model,predictors=joint.PREDICTORS,task="same_day"),folder/"predictor_hgb.joblib")
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"validation_metrics.csv",index=False)
    data=pd.read_csv(ROOT/"data"/"supplied_data.csv",float_precision="round_trip")
    data["date"]=pd.to_datetime(data.Date.astype(str),format="%Y%m%d")
    # The supplied dates after the last validation endpoint never enter a fold.
    data=ex.engineer(data[data.date<=pd.Timestamp("2023-08-31")].sort_values("date").reset_index(drop=True))
    names=list(FOLDS) if args.stage=="all" else ["main"] if args.stage=="main" else ["historical_2020","historical_2021"]
    for name in names:
        event("fold_preparation_started",fold=name)
        fold=Fold(name,data,cfg,out/f"fold_{name}",device)
        event("fold_prepared",fold=name,n_train=len(fold.ids),n_validation=len(fold.validation),
            clusters=len(fold.counts),B=fold.cluster["B"],original_trigger=fold.cluster["expansion_triggered"])
        policies=protocol["main_policies"] if name=="main" else protocol["historical_policies"]
        weights=protocol["main_synthetic_weights"] if name=="main" else protocol["historical_synthetic_weights"]
        total=round(len(fold.ids)*protocol["ratio"])
        for seed in SEEDS:
            fit(fold,seed,"none","no_augmentation",0.)
            for policy in policies:
                quotas=fold.quotas(policy,total)
                ex.dump_json(fold.folder/f"quota_{policy}.json",dict(total=total,quotas=quotas.tolist(),
                    eligible_counts=np.bincount(fold.labels).tolist(),ap_counts=fold.counts.tolist(),
                    maximum_class_share=float(quotas.max()/total),real_distribution=fold.real_diagnostics(quotas)))
                bootstrap=fold.bootstrap(quotas,seed)
                for weight in weights:
                    fit(fold,seed,policy,"bootstrap",weight,bootstrap)
                for role in ["no_covariance","covariance"]:
                    folder=fold.folder/f"seed_{seed}"/policy/role
                    folder.mkdir(parents=True,exist_ok=True)
                    use_cfg=dict(fold.cfg,gan_class_probabilities=(quotas/quotas.sum()).tolist())
                    if (folder/"model.pt").exists():
                        saved=torch.load(folder/"model.pt",map_location=device,weights_only=True)
                        if saved["config"]!=use_cfg:
                            raise RuntimeError("Checkpoint parameters disagree with frozen fold settings.")
                        g=joint.BoundedGenerator(len(joint.PRIMITIVES),use_cfg,saved["generator"]["class_means"].cpu().numpy()).to(device)
                        g.load_state_dict(saved["generator"]);g.eval()
                        event("checkpoint_reused",fold=name,seed=seed,policy=policy,role=role)
                    else:
                        event("generator_training_started",fold=name,seed=seed,policy=policy,role=role)
                        g=ex.train_gan(fold.context,fold.real,fold.mapping,use_cfg,
                            "full" if role=="covariance" else "no_covariance",seed,folder,device,
                            fold.labels,generator_factory=joint.BoundedGenerator)
                    frame,completion=joint.generate_fixed_set(g,fold.mapping,fold.context,fold.ids,fold.labels,
                        fold.counts,quotas,fold.selected,fold.centers,fold.cluster,use_cfg,seed,device)
                    frame.to_csv(folder/"synthetic.csv",index=False)
                    completion.to_csv(folder/"quota_completion.csv",index=False)
                    quality=joint.accepted_physics(frame,fold.train,total)
                    quality_row=dict(fold=name,seed=seed,policy=policy,role=role,**quality)
                    qualities=[r for r in qualities if not (r["fold"]==name and r["seed"]==seed and r["policy"]==policy and r["role"]==role)]
                    qualities.append(quality_row)
                    pd.DataFrame(qualities).to_csv(out/"accepted_quality.csv",index=False)
                    event("generator_complete",fold=name,seed=seed,policy=policy,role=role,
                        accepted=len(frame),total=total,physics_passed=quality["passed"],
                        corr_pm_ri_proxy=quality["corr_pm_ri_proxy"],peak_exceedance_rate=quality["peak_exceedance_rate"])
                    if quality["quota_complete"] and quality["finite"]:
                        # Failed covariance gates remain in the comparison; they
                        # cannot be promoted merely for a favorable prediction.
                        for weight in weights:
                            fit(fold,seed,policy,role,weight,frame)
                    del g
                    event("profile_predictions_complete",fold=name,seed=seed,policy=policy,role=role,validation_fits=len(rows))
        ex.dump_json(fold.folder/"fold_complete.json",dict(completed=True,validation_fits=sum(r["fold"]==name for r in rows),
            n_gans=len(SEEDS)*len(policies)*2,test_evaluations=0))
    complete=all((out/f"fold_{name}"/"fold_complete.json").exists() for name in FOLDS)
    ex.dump_json(out/"stage_complete.json",dict(stage=args.stage,complete_all_folds=complete,
        validation_fits=len(rows),generated_sets=len(qualities),elapsed_seconds=time.time()-started,test_evaluations=0))
    if complete:
        ex.dump_json(out/"full_environment_complete.json",dict(completed=True,validation_fits=len(rows),
            generated_sets=len(qualities),expected_gans=24,seeds=SEEDS,no_test_evaluation=True,
            all_failed_physics_arms_retained=True,historical_parameters_not_selected_by_main_results=True))
    event("stage_complete",stage=args.stage,complete_all_folds=complete,validation_fits=len(rows),generated_sets=len(qualities))


if __name__=="__main__":
    main()
