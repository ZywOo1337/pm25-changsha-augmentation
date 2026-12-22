"""Bounded iterative validation search, frozen three-seed replication and audit.

Test labels are excluded from the search frame. Existing test dates are a
retrospective evaluation, not a newly unseen holdout.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time

import run_experiment as ex
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from optimization_utils import allocate_with_caps, POLICIES

ROOT=Path(__file__).resolve().parent


def short_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()[:12]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_model(spec,seed):
    params=dict(spec["params"])
    if spec["kind"]=="rf":
        return RandomForestRegressor(**params,random_state=seed,n_jobs=4)
    if spec["kind"]=="hgb":
        return HistGradientBoostingRegressor(**params,random_state=seed,early_stopping=False)
    return make_pipeline(StandardScaler(),SVR(**params))


def fit_weighted(model,spec,x,y,weights):
    kwargs={"svr__sample_weight":weights} if spec["kind"]=="svr" else {"sample_weight":weights}
    return model.fit(x,y,**kwargs)


def model_grid(kind,task):
    if kind=="rf":
        params=[dict(n_estimators=200,min_samples_leaf=leaf,max_features=feature) for leaf,feature in itertools.product([2,3,5],[.8,1.])]
        legacy=dict(n_estimators=200,min_samples_leaf=3,max_features=.8)
    elif kind=="hgb":
        legacy=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=1.)
        params=[legacy]+[dict(max_iter=300,learning_rate=lr,max_leaf_nodes=leaves,min_samples_leaf=20,l2_regularization=1.)
            for lr,leaves in itertools.product([.05,.1],[7,15,31])]
    else:
        legacy=dict(C=50.,epsilon=2.,gamma="scale")
        params=[dict(C=c,epsilon=2.,gamma="scale") for c in [10.,30.,50.]]+[dict(C=50.,epsilon=e,gamma="scale") for e in [1.,3.]]
    result=[dict(kind=kind,params=legacy,calendar=False)]
    for param,calendar in itertools.product(params,[False,True] if task=="same_day" else [False]):
        spec=dict(kind=kind,params=param,calendar=calendar)
        if spec not in result:
            result.append(spec)
    return result


def validation_score(row,reference):
    keys=["rmse_all","rmse_pollution","segment_a_rmse_all","segment_a_rmse_pollution","segment_b_rmse_all","segment_b_rmse_pollution"]
    return float(np.mean([row[k]/max(reference[k],1e-6) for k in keys if row.get(k) is not None and reference.get(k) is not None]))


def passes_guard(row,reference):
    return row["rmse_all"]<=reference["rmse_all"]*1.05 and all(row[f"segment_{s}_rmse_all"]<=reference[f"segment_{s}_rmse_all"]*1.10 for s in ["a","b"])


class Experiment:
    def __init__(self,source,out):
        self.source,self.out=source,out
        self.cfg=read_json(source/"config_used.json")
        self.prep=read_json(source/"preprocessing.json")
        self.cluster=read_json(source/"clustering.json")
        data=pd.read_csv(source/"processed_data.csv",parse_dates=["date"],float_precision="round_trip")
        # Search and generator functions never receive the test-period rows.
        self.data=data[data.date<=pd.Timestamp(self.cfg["validation_end"])].reset_index(drop=True)
        self.selected=self.prep["selected"]
        self.primitives=self.prep["primitive_names"]
        self.full_names=self.prep["full_names"]
        self.length=self.cfg["window"]
        self.ids=np.arange(self.length,len(self.data))
        self.train_ids=self.ids[self.data.date.iloc[self.ids].to_numpy()<=np.datetime64(self.cfg["train_end"])]
        self.val_ids=self.ids[self.data.date.iloc[self.ids].to_numpy()>np.datetime64(self.cfg["train_end"])]
        self.train=self.data[self.data.date<=pd.Timestamp(self.cfg["train_end"])]
        self.y_train=self.data.PM25.to_numpy()[self.train_ids]
        self.y_val=self.data.PM25.to_numpy()[self.val_ids]
        self.seg_a=self.data.date.iloc[self.val_ids].to_numpy()<=np.datetime64("2022-12-31")
        self.labels=pd.read_csv(source/"training_clusters.csv").cluster.to_numpy(int)
        self.counts=np.array(self.cluster["counts"])
        self.centers=pd.read_csv(source/"cluster_centers.csv",float_precision="round_trip")
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.minimum=np.array(self.prep["full_minimum"])
        self.span=np.array(self.prep["full_span"])
        values=((self.data[self.full_names].to_numpy()-self.minimum)/self.span).astype(np.float32)
        self.context,_,_=ex.construct_windows(values[:,:len(self.primitives)],self.length)
        self.real=values[self.train_ids]
        self.mapping=ex.PhysicalMap(self.primitives,self.minimum[:len(self.primitives)],self.span[:len(self.primitives)],self.minimum,self.span).to(self.device)
        self.feature_cache={}
        self.baselines={}
        self.predictor_specs={}
        self.search=[]
        self.generators={}
        self.pools={}
        self.journal=read_json(out/"progress.json") if (out/"progress.json").exists() else []
        self.started=time.time()

    def progress(self,event,**details):
        record={"timestamp":datetime.now(timezone(timedelta(hours=8))).isoformat(),"event":event,**details}
        self.journal.append(record)
        ex.dump_json(self.out/"progress.json",self.journal)
        print(event+" "+json.dumps(details,ensure_ascii=False),flush=True)

    def features(self,task,calendar,ids,generated=None,data=None):
        if data is None:
            key=(task,calendar)
            if key not in self.feature_cache:
                x=ex.task_features(self.data,self.selected,self.ids,self.length,task)
                if task=="same_day" and calendar:
                    day=self.data.date.iloc[self.ids].dt.dayofyear.to_numpy()
                    x=np.column_stack([x,np.sin(2*np.pi*day/365.25),np.cos(2*np.pi*day/365.25)])
                self.feature_cache[key]=x
            if generated is None or task=="next_day":
                return self.feature_cache[key][ids-self.length]
            x=generated[self.selected].to_numpy(float)
            if calendar:
                day=self.data.date.iloc[ids].dt.dayofyear.to_numpy()
                x=np.column_stack([x,np.sin(2*np.pi*day/365.25),np.cos(2*np.pi*day/365.25)])
            return x
        x=ex.task_features(data,self.selected,ids,self.length,task,generated)
        if task=="same_day" and calendar:
            day=data.date.iloc[ids].dt.dayofyear.to_numpy()
            x=np.column_stack([x,np.sin(2*np.pi*day/365.25),np.cos(2*np.pi*day/365.25)])
        return x

    def evaluate(self,spec,task,generated=None,weight=1.,seed=42):
        x=self.features(task,spec["calendar"],self.train_ids)
        y=self.y_train
        weights=np.ones(len(y))
        if generated is not None and len(generated):
            sx=self.features(task,spec["calendar"],generated.context_id.to_numpy(int),generated)
            x=np.concatenate([x,sx]);y=np.concatenate([y,generated.PM25.to_numpy()])
            weights=np.concatenate([weights,np.full(len(generated),weight)])
        model=fit_weighted(make_model(spec,seed),spec,x,y,weights)
        prediction=model.predict(self.features(task,spec["calendar"],self.val_ids))
        result=ex.metrics(self.y_val,prediction)
        for name,mask in [("a",self.seg_a),("b",~self.seg_a)]:
            m=ex.metrics(self.y_val[mask],prediction[mask])
            result.update({f"segment_{name}_{key}":value for key,value in m.items()})
        return result,model

    def tune_predictors(self):
        records=[]
        for task,kind in itertools.product(self.cfg["tasks"],self.cfg["models"]):
            candidates=[];reference=None
            for index,spec in enumerate(model_grid(kind,task)):
                metrics,_=self.evaluate(spec,task)
                if reference is None:
                    reference=metrics
                row={"task":task,"kind":kind,"spec":spec,"index":index,**metrics}
                row.update(score=validation_score(row,reference),guard=passes_guard(row,reference))
                candidates.append(row);records.append({**row,"spec":json.dumps(spec,sort_keys=True)})
            selected=min([r for r in candidates if r["guard"]],key=lambda r:(r["score"],r["index"]))
            self.predictor_specs[task,kind]=selected["spec"]
            self.baselines[task,kind]=selected
            self.search.append(dict(task=task,kind=kind,generator="no_augmentation",policy="none",ratio=0.,synthetic_weight=0.,n_generated=0,
                predictor_spec=json.dumps(selected["spec"],sort_keys=True),score=1.,guard=True,**{k:v for k,v in selected.items() if k not in {"task","kind","spec","index","score","guard"}}))
            self.progress("predictor_selected",task=task,kind=kind,score=selected["score"],rmse_all=selected["rmse_all"],rmse_pollution=selected["rmse_pollution"],spec=selected["spec"])
        pd.DataFrame(records).to_csv(self.out/"round1_predictor_grid.csv",index=False)
        ex.dump_json(self.out/"predictor_specs.json",{f"{task}:{kind}":spec for (task,kind),spec in self.predictor_specs.items()})

    def load_generator(self,variant,checkpoint=None):
        checkpoint=checkpoint or self.source/"seed_42"/variant/"model.pt"
        saved=torch.load(checkpoint,map_location=self.device,weights_only=True)
        cfg=saved["config"]
        means=saved["generator"]["class_means"].detach().cpu().numpy()
        g=ex.Generator(len(self.primitives),cfg,means).to(self.device)
        g.load_state_dict(saved["generator"]);g.eval()
        self.generators[variant]=(g,cfg)
        ex.dump_json(self.out/"pools"/f"{variant}_checkpoint.json",{"source":str(checkpoint),"sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),"config":cfg})
        return g,cfg

    def make_pool(self,name,g=None,cfg=None,seed=42,capacity=256,required_quotas=None):
        self.progress("pool_started",generator=name,capacity_per_class=capacity,seed=seed)
        rng=np.random.default_rng(seed+915)
        torch.manual_seed(seed+915)
        frames=[];completion=[]
        for cluster in range(len(self.counts)):
            candidates=np.flatnonzero(self.labels[self.train_ids]==cluster)
            accepted,attempts=0,0
            for _ in range(40):
                if accepted>=capacity:break
                size=capacity-accepted if g is None else min(1024,max(128,(capacity-accepted)*3))
                chosen=rng.choice(candidates,size=size,replace=True)
                if g is None:
                    frame=self.data.iloc[self.train_ids[chosen]][self.full_names].copy().reset_index(drop=True)
                    good=np.arange(size)
                else:
                    c=torch.as_tensor(self.context[chosen],dtype=torch.float32,device=self.device)
                    regime=torch.full((size,),cluster,dtype=torch.long,device=self.device)
                    with torch.no_grad():
                        _,raw=self.mapping(g(c,torch.randn(size,cfg["noise_dim"],device=self.device),regime))
                    frame=pd.DataFrame(raw.cpu().numpy(),columns=self.full_names)
                    labels=ex.classify_generated(frame,self.selected,self.centers,self.cluster)
                    good=np.flatnonzero(labels==cluster)[:capacity-accepted]
                frame=frame.iloc[good].copy()
                frame["context_id"]=self.train_ids[chosen[good]]
                frame["requested_cluster"]=cluster;frame["assigned_cluster"]=cluster
                frames.append(frame);accepted+=len(frame);attempts+=size
            minimum=capacity if required_quotas is None else int(required_quotas[cluster])
            completion.append(dict(cluster=cluster,requested_capacity=capacity,minimum_required=minimum,accepted=accepted,attempted=attempts))
            if accepted<minimum:
                raise RuntimeError(f"{name}: class {cluster} only {accepted}/{capacity}; no fabricated fallback.")
        pool=pd.concat(frames,ignore_index=True)
        folder=self.out/"pools";folder.mkdir(exist_ok=True)
        pool.to_csv(folder/f"{name}_seed_{seed}.csv",index=False)
        pd.DataFrame(completion).to_csv(folder/f"{name}_seed_{seed}_completion.csv",index=False)
        ex.dump_json(folder/f"{name}_seed_{seed}_quality.json",ex.quality(pool,self.train,self.train.PM25.max()))
        self.pools[name]=pool
        self.progress("pool_complete",generator=name,rows=len(pool),seed=seed)
        return pool

    def subsample(self,pool,ratio,policy,seed=42):
        total=round(len(self.train_ids)*ratio)
        params=POLICIES[policy]
        counts=pool.requested_cluster.value_counts().reindex(np.arange(len(self.counts)),fill_value=0).to_numpy(int)
        quotas=allocate_with_caps(self.counts,total,available=counts,**params)
        rng=np.random.default_rng(seed+int(ratio*100000)+list(POLICIES).index(policy)*101)
        samples=[]
        for cluster,quota in enumerate(quotas):
            frame=pool[pool.requested_cluster==cluster]
            samples.append(frame.iloc[rng.choice(len(frame),size=quota,replace=False)])
        return pd.concat(samples,ignore_index=True),quotas

    def search_pool(self,name,pool,profiles=None,stage="round1"):
        if profiles is None:
            profiles=list(itertools.product([.025,.05,.1,.2],POLICIES,[.25,.5,1.]))
        for number,(ratio,policy,weight) in enumerate(profiles):
            generated,quotas=self.subsample(pool,ratio,policy)
            for task,kind in itertools.product(self.cfg["tasks"],self.cfg["models"]):
                spec=self.predictor_specs[task,kind]
                metrics,_=self.evaluate(spec,task,generated,weight)
                baseline=self.baselines[task,kind]
                row=dict(stage=stage,generator=name,task=task,kind=kind,policy=policy,ratio=ratio,synthetic_weight=weight,
                    n_generated=len(generated),maximum_class_share=float(quotas.max()/max(1,quotas.sum())),
                    predictor_spec=json.dumps(spec,sort_keys=True),**metrics)
                row.update(score=validation_score(row,baseline),guard=passes_guard(row,baseline))
                self.search.append(row)
            if (number+1)%12==0 or number+1==len(profiles):
                pd.DataFrame(self.search).to_csv(self.out/"validation_search.csv",index=False)
                eligible=[r for r in self.search if r["guard"] and r["generator"]==name]
                best=min(eligible or [r for r in self.search if r["generator"]==name],key=lambda r:r["score"])
                self.progress("search_progress",stage=stage,generator=name,profiles_done=number+1,total_profiles=len(profiles),best_score=best["score"],best_task=best["task"],best_kind=best["kind"],any_candidate_passes_guard=bool(eligible))

    def second_round(self):
        full_rows=[r for r in self.search if r["generator"]=="full" and r["guard"]]
        if not full_rows:
            full_rows=[r for r in self.search if r["generator"]=="full"]
            self.progress("round1_full_not_promoted",reason="No full-constraint profile satisfies validation guard; investigate nearby settings without promoting failed candidates.")
        top=sorted(full_rows,key=lambda r:r["score"])
        profiles=[]
        for row in top:
            key=(row["ratio"],row["policy"],row["synthetic_weight"])
            if key not in profiles:profiles.append(key)
            if len(profiles)==4:break
        ex.dump_json(self.out/"round2_profiles_predeclared.json",profiles)
        for weight in [.1,.2,.3]:
            cfg=dict(self.cfg,physics_weight=weight,peak_weight=weight,peak_standardize=True)
            name=f"full_std_{weight:g}"
            directory=self.out/"round2_generators"/name
            self.progress("round2_training",generator=name,weight=weight,peak_standardize=True)
            g=ex.train_gan(self.context[:len(self.train_ids)],self.real,self.mapping,cfg,"full",42,directory,self.device,self.labels[self.train_ids])
            self.generators[name]=(g,cfg)
            pool=self.make_pool(name,g,cfg)
            self.search_pool(name,pool,profiles,"round2")

    def freeze(self):
        choices=[]
        for task,kind in itertools.product(self.cfg["tasks"],self.cfg["models"]):
            rows=[r for r in self.search if r["task"]==task and r["kind"]==kind and r["guard"] and r["generator"] not in {"bootstrap","unconstrained"}]
            best=min(rows,key=lambda r:(r["score"],r["ratio"],r["synthetic_weight"]))
            # If no constrained candidate beats baseline, preserve the zero-expansion decision.
            if best["score"]>=1:
                best=next(r for r in self.search if r["task"]==task and r["kind"]==kind and r["generator"]=="no_augmentation")
            choices.append(best)
        nonzero=[r for r in choices if r["ratio"]>0]
        # A single common mechanism configuration is picked on validation only,
        # even if its best task/model uses a different ratio in deployment.
        full_candidates=[r for r in self.search if r["guard"] and r["generator"].startswith("full")]
        if not full_candidates:
            full_candidates=[r for r in self.search if r["generator"].startswith("full")]
            self.progress("no_constrained_candidate_promoted",reason="Mechanism replication is diagnostic; deployment remains zero augmentation.")
        primary=sorted(full_candidates,key=lambda r:(r["score"],r["ratio"],r["synthetic_weight"]))[0]
        frozen={"timestamp":datetime.now(timezone(timedelta(hours=8))).isoformat(),"test_used_for_selection":False,
            "test_period_status":"previously viewed; retrospective evaluation only", "deployment_choices":choices,"mechanism_configuration":primary,
            "replication_seeds":[42,2026,3407],"roles":{"selected_full":"full constraint candidate picked on validation",
            "unconstrained":"same architecture, quota, ratio and weight, all soft mechanism penalties disabled", "bootstrap":"same quota and weights, real sample repetition", "no_augmentation":"same predictor and real training records"}}
        ex.dump_json(self.out/"frozen_choices.json",frozen)
        self.progress("parameters_frozen",generator=primary["generator"],task=primary["task"],kind=primary["kind"],score=primary["score"],policy=primary["policy"],ratio=primary["ratio"],synthetic_weight=primary["synthetic_weight"],nonzero_deployment_choices=len(nonzero))
        return frozen

    def replicate(self,frozen):
        setting=frozen["mechanism_configuration"]
        name=setting["generator"]
        g0,cfg0=self.generators[name]
        validations=pd.read_csv(self.out/"replication_validation.csv").to_dict("records") if (self.out/"replication_validation.csv").exists() else []
        tests=pd.read_csv(self.out/"retrospective_test_metrics.csv").to_dict("records") if (self.out/"retrospective_test_metrics.csv").exists() else []
        quality=pd.read_csv(self.out/"replication_synthetic_quality.csv").to_dict("records") if (self.out/"replication_synthetic_quality.csv").exists() else []
        required=allocate_with_caps(self.counts,round(len(self.train_ids)*setting["ratio"]),**POLICIES[setting["policy"]])
        # The choices file exists before test rows or errors are evaluated here.
        full_data=pd.read_csv(self.source/"processed_data.csv",parse_dates=["date"],float_precision="round_trip")
        test_ids=np.flatnonzero(full_data.date.to_numpy()>np.datetime64(self.cfg["validation_end"]))
        test_y=full_data.PM25.to_numpy()[test_ids]
        self.progress("replication_started",seeds=frozen["replication_seeds"],configuration=name)
        for seed in frozen["replication_seeds"]:
            if len([r for r in tests if r["seed"]==seed])==len(self.cfg["tasks"])*len(self.cfg["models"])*4:
                self.progress("replication_seed_reused",seed=seed,reason="All fixed-configuration outputs already saved.")
                continue
            pools={}
            for role in ["selected_full","unconstrained","bootstrap"]:
                cfg=dict(cfg0)
                cache=self.out/"pools"/f"replicate_{role}_seed_{seed}.csv"
                if cache.exists():
                    pool=pd.read_csv(cache,float_precision="round_trip")
                    if role!="bootstrap":pool[self.full_names]=pool[self.full_names].astype(np.float32)
                    self.progress("replication_pool_reused",seed=seed,role=role)
                elif role=="bootstrap":
                    pool=self.make_pool(f"replicate_{role}",seed=seed,required_quotas=required)
                elif seed==42:
                    pool=self.pools[name if role=="selected_full" else "unconstrained"]
                else:
                    directory=self.out/"replication"/f"seed_{seed}"/role
                    if (directory/"model.pt").exists():
                        g,cfg=self.load_generator(f"{role}_{seed}",directory/"model.pt")
                        self.progress("replication_model_reused",seed=seed,role=role)
                    else:
                        self.progress("replication_training",seed=seed,role=role)
                        variant="full" if role=="selected_full" else "unconstrained"
                        g=ex.train_gan(self.context[:len(self.train_ids)],self.real,self.mapping,cfg,variant,seed,
                            directory,self.device,self.labels[self.train_ids])
                    pool=self.make_pool(f"replicate_{role}",g,cfg,seed,required_quotas=required)
                generated,quotas=self.subsample(pool,setting["ratio"],setting["policy"],seed)
                pools[role]=generated
                folder=self.out/"replication"/f"seed_{seed}"/role;folder.mkdir(parents=True,exist_ok=True)
                generated.to_csv(folder/"selected_synthetic.csv",index=False)
                pd.DataFrame({"cluster":np.arange(len(quotas)),"original_count":self.counts,"generated_count":quotas}).to_csv(folder/"quotas.csv",index=False)
                quality.append(dict(seed=seed,role=role,**ex.quality(generated,self.train,self.train.PM25.max())))
            for task,kind,role in itertools.product(self.cfg["tasks"],self.cfg["models"],["no_augmentation","selected_full","unconstrained","bootstrap"]):
                spec=self.predictor_specs[task,kind]
                generated=None if role=="no_augmentation" else pools[role]
                m,model=self.evaluate(spec,task,generated,setting["synthetic_weight"],seed)
                validations.append(dict(seed=seed,task=task,kind=kind,role=role,**m))
                prediction=model.predict(self.features(task,spec["calendar"],test_ids,data=full_data))
                tests.append(dict(seed=seed,task=task,kind=kind,role=role,ratio=0 if role=="no_augmentation" else setting["ratio"],
                    synthetic_weight=0 if role=="no_augmentation" else setting["synthetic_weight"],policy="none" if role=="no_augmentation" else setting["policy"],**ex.metrics(test_y,prediction)))
                folder=self.out/"replication"/f"seed_{seed}"/role;folder.mkdir(parents=True,exist_ok=True)
                pd.DataFrame({"date":full_data.date.iloc[test_ids].to_numpy(),"observed_pm25":test_y,"predicted_pm25":prediction}).to_csv(folder/f"predictions_{task}_{kind}.csv",index=False)
            pd.DataFrame(validations).to_csv(self.out/"replication_validation.csv",index=False)
            pd.DataFrame(tests).to_csv(self.out/"retrospective_test_metrics.csv",index=False)
            pd.DataFrame(quality).to_csv(self.out/"replication_synthetic_quality.csv",index=False)
            self.progress("replication_seed_complete",seed=seed,test_not_used_to_modify_choices=True)
        return pd.DataFrame(validations),pd.DataFrame(tests),pd.DataFrame(quality)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,default=ROOT/"outputs"/"controlled_stable_pilot")
    parser.add_argument("--output",type=Path,default=ROOT/"outputs"/"optimization_20261013_batch1")
    parser.add_argument("--resume-replication",action="store_true")
    args=parser.parse_args()
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if (out/"optimization_complete.json").exists():raise FileExistsError("Completed batch cannot be overwritten.")
    if (out/"progress.json").exists() and not args.resume_replication:raise FileExistsError("Existing batch cannot be overwritten. Use a new output directory or resume frozen replication.")
    torch.set_num_threads(4)
    source=args.source
    if not (source/"run_complete.json").exists():raise RuntimeError("Source experiment is incomplete.")
    code=[Path(__file__),ROOT/"run_experiment.py",ROOT/"physics.py",ROOT/"optimization_utils.py"]
    snapshot=out/("code_snapshot_resume" if args.resume_replication else "code_snapshot");snapshot.mkdir(exist_ok=True)
    for f in code:shutil.copyfile(f,snapshot/f.name)
    if args.resume_replication:
        frozen=read_json(out/"frozen_choices.json")
        experiment=Experiment(source,out)
        specs=read_json(out/"predictor_specs.json")
        experiment.predictor_specs={tuple(k.split(":")):v for k,v in specs.items()}
        setting=frozen["mechanism_configuration"];name=setting["generator"]
        checkpoint=out/"round2_generators"/name/"model.pt" if name.startswith("full_std_") else source/"seed_42"/"full"/"model.pt"
        experiment.load_generator(name,checkpoint)
        for role in [name,"unconstrained"]:
            frame=pd.read_csv(out/"pools"/f"{role}_seed_42.csv",float_precision="round_trip")
            frame[experiment.full_names]=frame[experiment.full_names].astype(np.float32)
            experiment.pools[role]=frame
        experiment.progress("resume_frozen_replication",reason="Candidate pool capacity may be incomplete if every final frozen class quota is available. Hyperparameters unchanged.")
        ex.dump_json(out/"resume_amendment.json",{"frozen_choices_sha256":hashlib.sha256((out/"frozen_choices.json").read_bytes()).hexdigest(),
            "parameters_changed":False,"change":"Distinguish candidate capacity from final required quotas; reuse completed models and seeds.",
            "code_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in code}})
        experiment.replicate(frozen)
        ex.dump_json(out/"optimization_complete.json",{"elapsed_seconds_resumed":time.time()-experiment.started,"completed_rounds":2,
            "replication_seeds":[42,2026,3407],"validation_candidates":len(pd.read_csv(out/"validation_search.csv")),
            "test_used_for_selection":False,"test_is_retrospective":True,"all_seed_results_retained":True,"resumed":True})
        print(f"Optimization batch complete: {out}",flush=True)
        return
    ex.dump_json(out/"protocol_frozen_before_search.json",{"source":str(source),"seeds":[42,2026,3407],
        "round1_ratios":[.025,.05,.1,.2],"quota_policies":POLICIES,"synthetic_weights":[.25,.5,1.],
        "round2_physics_weights":[.1,.2,.3],"peak_standardization_round2":"training_standard_deviation",
        "test_period_status":"previously viewed; not a new blind test","no_test_scores_during_search":True,
        "code_sha256":{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in code}})
    experiment=Experiment(source,out)
    experiment.progress("batch_started",train_rows=len(experiment.train_ids),validation_rows=len(experiment.val_ids),test_rows_in_search_frame=0)
    experiment.tune_predictors()
    for name in ["bootstrap","unconstrained","full"]:
        if name=="bootstrap":pool=experiment.make_pool(name)
        else:
            g,cfg=experiment.load_generator(name);pool=experiment.make_pool(name,g,cfg)
        experiment.search_pool(name,pool)
    experiment.second_round()
    frozen=experiment.freeze()
    v,t,q=experiment.replicate(frozen)
    ex.dump_json(out/"optimization_complete.json",{"elapsed_seconds":time.time()-experiment.started,
        "completed_rounds":2,"replication_seeds":[42,2026,3407],"validation_candidates":len(experiment.search),
        "test_used_for_selection":False,"test_is_retrospective":True,"all_seed_results_retained":True})
    print(f"Optimization batch complete: {out}",flush=True)


if __name__=="__main__":main()
