"""Reallocate existing qualified candidates within their requested AP class.

No new GAN draws, no relaxed row/bank criterion, no cross-class substitution.
The original slot policy and all its failed results remain immutable.
"""
from pathlib import Path
import sys, json, hashlib
import run_experiment as ex
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import aligned_reference_pipeline_20261021 as data
from run_patent_aligned_reference_20261021 import state
from run_patent_lipschitz_repair_20261020 import bank_quality
from run_patent_anchor_mass_20261020 import anchor_weights

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"outputs/patent_aligned_reference_20261021"
OUT=BASE/"allocation_repair"
SEEDS=[42,2026,3407]
ARMS=["R22","G_no_cov_slot","G_phys_slot","G_no_cov_pool","G_phys_pool","D_no_cov_pool","D_phys_pool"]
def js(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def csv(p):return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})
def dump(p,v):ex.dump_json(p,v)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def allocate(eligible, requested, old_pick):
    """Keep old choices, then fill deficits from unused SAME-class candidates.

    Attempt-major order prevents consuming all 64 draws of one slot first.
    Every supplied flat candidate is used at most once.
    """
    eligible=np.asarray(eligible,bool); requested=np.asarray(requested,int)
    old_pick=np.asarray(old_pick,int)
    if len(eligible)!=64*len(requested) or len(np.unique(old_pick))!=len(old_pick):
        raise ValueError("Unexpected fixed candidate grid")
    labels=np.repeat(requested,64)
    if not eligible[old_pick].all():raise ValueError("Old selections must already pass")
    keep=np.zeros(len(eligible),bool);keep[old_pick]=True
    answer=[];rows=[]
    for c in np.unique(requested):
        q=int((requested==c).sum())
        selected=old_pick[labels[old_pick]==c]
        candidates=np.flatnonzero(eligible&(labels==c)&~keep)
        order=np.lexsort((candidates//64,candidates%64))
        fill=candidates[order][:max(q-len(selected),0)]
        pick=np.r_[selected,fill]
        answer.extend(pick.tolist())
        rows.append(dict(AP_class=int(c),requested=q,slot_accepted=len(selected),
                         all_eligible_candidates=int((eligible&(labels==c)).sum()),
                         pooled_accepted=len(pick),filled=len(fill),remaining=q-len(pick)))
    a=np.asarray(answer,int)
    assert len(np.unique(a))==len(a) and eligible[a].all()
    return a,rows


def tests():
    request=np.array([0,0,1])
    good=np.zeros(192,bool);good[[0,1,128]]=True
    picked,r=allocate(good,request,[0,128])
    assert picked.tolist()==[0,1,128] and sum(x["remaining"] for x in r)==0
    # Surplus from another class must never fill a missing class.
    good=np.zeros(192,bool);good[[0,1,2]]=True
    picked,r=allocate(good,request,[0])
    assert len(picked)==2 and r[1]["remaining"]==1
    # A complete old bank is retained exactly, with no new selections.
    good=np.zeros(192,bool);good[[0,1,64,128]]=True
    picked,r=allocate(good,request,[0,64,128])
    assert picked.tolist()==[0,64,128]
    return dict(passed=True,within_class_only=True,no_candidate_repeated=True,
                complete_banks_unchanged=True,empty_class_not_fabricated=True)


def run():
    assert js(BASE/"independent_verification.json")["passed"]
    OUT.mkdir(exist_ok=False)
    dump(OUT/"protocol_before_allocation.json",dict(
        motivation="Training-only candidate audit finds per-slot exhaustion despite spare valid draws within the same AP class.",
        policy="Keep every original selected candidate. Fill only missing class quota with unused eligible candidates from same class in attempt-major then slot-major order. No new draws.",
        inherited="Same18 GAN checkpoints, same candidate tensors, same row and whole-bank qualification, same quotas, same parent weighting and HGB parameters.",
        seeds=SEEDS,arms=ARMS,folds=data.FOLDS,
        adoption="All9 phys banks qualify; every seed overall/high improve vs R22, high>=5%; ordinary<=1% worse; missed/false segments do not increase; beat corresponding real duplication. Separate compare G_phys_pool to slot and no_cov_pool.",
        exploratory="This protocol is fixed after seeing first-stage results. Historical evaluation already used repeatedly, not an independent confirmation.",
        no_new_GAN_fits=True,no_new_candidates=True,no_relaxed_qualification=True,
        no_cross_class_substitution=True,no_original_label_changes=True,no_outer_test=True))
    dump(OUT/"unit_checks.json",tests())
    sources=[BASE/"predictions_full_calendar.csv",BASE/"fit_ledger.csv",BASE/"independent_verification.json",
             Path(__file__)]
    for fold in data.FOLDS:
        fd=BASE/f"fold_{fold[0]}"
        sources += [fd/"training_bundle.npz",fd/"training_metadata.json",fd/"real_train.csv"]
        for seed in SEEDS:
            sd=fd/f"seed_{seed}"
            sources.append(sd/"fixed_generation_plan.npz")
            for route in ["no_cov","phys"]:
                sources += [sd/route/"all_candidates.npz",sd/route/"model.pt",sd/route/"qualification.json"]
    hashes={str(p):sha(p) for p in sources};dump(OUT/"protected_sources.json",hashes)
    qualifications=[];classrows=[]
    for fold in data.FOLDS:
        name=fold[0];fd=BASE/f"fold_{name}"
        bundle,z,ap,meta=state(fd)
        for seed in SEEDS:
            sd=fd/f"seed_{seed}"
            plan=np.load(sd/"fixed_generation_plan.npz")
            ids=plan["context_ids"].ravel();labels=np.repeat(plan["requested"],64)
            for route in ["no_cov","phys"]:
                previous=sd/route
                dest=OUT/f"fold_{name}/seed_{seed}/{route}";dest.mkdir(parents=True)
                a=np.load(previous/"all_candidates.npz")
                pick,rows=allocate(a["eligible"],plan["requested"],a["selected_flat"])
                classrows.extend(dict(fold=name,seed=seed,route=route,**r) for r in rows)
                idx=ids[pick];raw=a["raw"][pick];lab=labels[pick]
                qa=bank_quality(raw,lab,z["raw"],z["labels"],ap,z["quotas"],bundle["minimum"],bundle["span"])
                if len(raw):
                    nr=np.bincount(z["labels"],minlength=len(z["quotas"]))
                    nf=np.bincount(lab,minlength=len(z["quotas"]))
                    w=nr[lab]/nf[lab];w/=w.sum()
                    b=z["regions"].mean(1);ref=z["raw"][:,0]
                    denom=max(ref.std()*b.std(),1e-8)
                    cr=np.mean((ref-ref.mean())*(b-b.mean()))/denom
                    cf=np.sum(w*(raw[:,0]-w@raw[:,0])*(b[idx]-w@b[idx]))/denom
                    qa.update(regional_covariance_absolute_error=float(abs(cr-cf)))
                    qa["qualified"]=bool(qa["qualified"] and abs(cr-cf)<=.20)
                else:qa["qualified"]=False
                oldqa=js(previous/"qualification.json")
                qa.update(fold=name,seed=seed,route=route,old_qualified=oldqa["qualified"],
                          old_accepted=oldqa["accepted"],new_accepted=len(raw),
                          newly_allocated=len(pick)-len(a["selected_flat"]),
                          exact_old_selection=np.array_equal(pick,a["selected_flat"]),
                          admitted_rows=len(raw) if qa["qualified"] else 0,
                          inherited_GAN_sha256=sha(previous/"model.pt"))
                for file,values in [("accepted",raw),("matched_real",z["raw"][idx])]:
                    t=pd.DataFrame(values,columns=data.FULL)
                    t[data.NEIGH]=z["regions"][idx]
                    t["parent_index"]=z["parent_positions"][idx]
                    t["calendar_id"]=z["calendar_ids"][idx]
                    t["context_endpoint"]=z["dates"][idx]
                    t["requested_class"]=lab
                    t.to_csv(dest/f"{file}.csv",index=False)
                np.savez_compressed(dest/"allocation.npz",selected_flat=pick)
                dump(dest/"qualification.json",qa);qualifications.append(qa)
    dump(OUT/"all_qualifications.json",qualifications)
    pd.DataFrame(classrows).to_csv(OUT/"class_allocation.csv",index=False)
    dump(OUT/"allocation_complete_before_scoring.json",dict(complete=True))
    f,calendar,_=data.load()
    oldpred=csv(BASE/"predictions_full_calendar.csv");oldledger=csv(BASE/"fit_ledger.csv")
    predictions=[];ledger=[];metrics=[];events=[]
    for fold in data.FOLDS:
        name=fold[0];trids,_,ev=data.fold_ids(calendar,fold)
        tr=f.iloc[trids].reset_index(drop=True)
        ok=calendar.evaluable.iloc[ev].to_numpy()
        val=f.iloc[ev[ok]]
        for seed in SEEDS:
            for arm in ARMS:
                fit=False;added=0;reason="inherited fixed model"
                reuse="R22" if arm=="R22" else arm.removesuffix("_slot") if arm.endswith("_slot") else None
                if arm.endswith("_pool"):
                    route=arm.split("_",1)[1].removesuffix("_pool")
                    dest=OUT/f"fold_{name}/seed_{seed}/{route}"
                    qa=js(dest/"qualification.json")
                    if not qa["qualified"]:
                        reuse="R22";reason="unqualified whole bank fallback"
                    elif qa["exact_old_selection"]:
                        reuse=arm.removesuffix("_pool")
                        added=qa["admitted_rows"];reason="same bank; reuse completed predictor"
                    else:
                        extra=csv(dest/("accepted.csv" if arm.startswith("G") else "matched_real.csv"))
                        parent=extra.parent_index.to_numpy(int)
                        assert np.array_equal(tr.Date.to_numpy()[parent],extra.context_endpoint)
                        weights,_=anchor_weights(len(tr),parent)
                        combined=pd.concat([tr,extra],ignore_index=True)
                        y=combined.PM25.to_numpy()-combined[data.NEIGH].mean(axis=1).to_numpy()
                        with threadpool_limits(limits=2):
                            model=ex.model_factory("hgb",seed,{})
                            model.fit(combined[data.FEATURES],y,sample_weight=weights)
                        path=dest/f"{arm}.joblib";joblib.dump(model,path)
                        fit=True;added=len(extra);reason="same-class quota allocation repaired"
                        np.savez_compressed(dest/f"{arm}_weights.npz",weights=weights,parent_ids=parent)
                if reuse is not None:
                    old=oldledger[(oldledger.fold==name)&(oldledger.seed==seed)&(oldledger.arm==reuse)].iloc[0]
                    path=Path(old.path);model=joblib.load(path)
                with threadpool_limits(limits=2):pp=model.predict(val[data.FEATURES])
                pp=np.maximum(pp+val[data.NEIGH].mean(axis=1).to_numpy(),0)
                whole=np.full(len(ev),np.nan);whole[ok]=pp
                dates=calendar.date.iloc[ev].to_numpy();target=f.PM25.iloc[ev].to_numpy()
                key=dict(fold=name,seed=seed,arm=arm)
                m,ee=data.evaluate_calendar(dates,target,whole,ok)
                metrics.append(dict(**key,**m));events.extend(dict(**key,**r) for r in ee)
                predictions.extend(dict(**key,date=d,reference_pm25=float(y),predicted_pm25=float(v),evaluable=bool(o))
                    for d,y,v,o in zip(dates,target,whole,ok))
                ledger.append(dict(**key,path=str(path.resolve()),model_sha256=sha(path),
                                   new_fit=fit,added_rows=added,reused_arm=reuse,reason=reason))
    pd.DataFrame(predictions).to_csv(OUT/"predictions_full_calendar.csv",index=False)
    pd.DataFrame(metrics).to_csv(OUT/"fold_metrics.csv",index=False)
    pd.DataFrame(events).to_csv(OUT/"event_metrics.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"fit_ledger.csv",index=False)
    assert all(sha(p)==h for p,h in hashes.items())
    dump(OUT/"completion.json",dict(completed=True,new_GAN_fits=0,new_candidates=0,
        new_HGB_fits=sum(r["new_fit"] for r in ledger),all_parent_sources_unchanged=True))
    print(pd.DataFrame(qualifications).groupby("route")[["old_qualified","qualified"]].sum().to_string(),flush=True)


def audit():
    assert js(OUT/"completion.json")["completed"]
    assert all(sha(p)==h for p,h in js(OUT/"protected_sources.json").items())
    f,calendar,_=data.load();ledger=csv(OUT/"fit_ledger.csv")
    pred=csv(OUT/"predictions_full_calendar.csv")
    metrics=csv(OUT/"fold_metrics.csv")
    tested=0;maxerror=0.
    for fold in data.FOLDS:
        name=fold[0];fd=BASE/f"fold_{name}"
        bundle,z,ap,meta=state(fd)
        for seed in SEEDS:
            sd=fd/f"seed_{seed}";plan=np.load(sd/"fixed_generation_plan.npz")
            lab=np.repeat(plan["requested"],64);ci=plan["context_ids"].ravel()
            for route in ["no_cov","phys"]:
                src=np.load(sd/route/"all_candidates.npz")
                dest=OUT/f"fold_{name}/seed_{seed}/{route}"
                a=np.load(dest/"allocation.npz")["selected_flat"]
                # Independent allocation implementation, class-by-class loops.
                expected=[]
                for c in sorted(set(plan["requested"])):
                    keep=[int(i) for i in src["selected_flat"] if lab[i]==c]
                    required=int(np.sum(plan["requested"]==c))-len(keep)
                    spare=sorted([int(i) for i in np.flatnonzero(src["eligible"]) if lab[i]==c and i not in keep],
                                 key=lambda i:(i%64,i//64))
                    expected.extend(keep+spare[:required])
                assert np.array_equal(a,expected)
                assert set(src["selected_flat"]).issubset(a.tolist())
                assert len(np.unique(a))==len(a) and src["eligible"][a].all()
                qa=js(dest/"qualification.json")
                raw=src["raw"][a];labels=lab[a]
                check=bank_quality(raw,labels,z["raw"],z["labels"],ap,z["quotas"],z["minimum"],z["span"])
                check["qualified"]=bool(check["qualified"] and qa["regional_covariance_absolute_error"]<=.20)
                assert check["qualified"]==qa["qualified"]
                # Recompute regional moment independently.
                nr=np.bincount(z["labels"],minlength=len(z["quotas"]))
                nf=np.bincount(labels,minlength=len(z["quotas"]))
                w=nr[labels]/nf[labels];w/=w.sum()
                b=z["regions"].mean(1);y=z["raw"][:,0];den=max(y.std()*b.std(),1e-8)
                cr=np.mean((y-y.mean())*(b-b.mean()))/den
                bg=b[ci[a]];cg=np.sum(w*(raw[:,0]-w@raw[:,0])*(bg-w@bg))/den
                assert abs(abs(cr-cg)-qa["regional_covariance_absolute_error"])<1e-10
                actual=csv(dest/"accepted.csv")
                np.testing.assert_array_equal(actual[data.FULL],raw)
                np.testing.assert_array_equal(actual[data.NEIGH],z["regions"][ci[a]])
                np.testing.assert_array_equal(actual.parent_index,z["parent_positions"][ci[a]])
                tested+=1
        trids,_,ev=data.fold_ids(calendar,fold);ok=calendar.evaluable.iloc[ev].to_numpy()
        for row in ledger[ledger.fold==name].itertuples():
            assert sha(row.path)==row.model_sha256
            model=joblib.load(row.path)
            with threadpool_limits(limits=2): pp=model.predict(f.iloc[ev[ok]][data.FEATURES])
            pp=np.maximum(pp+f.iloc[ev[ok]][data.NEIGH].mean(axis=1).to_numpy(),0)
            saved=pred[(pred.fold==name)&(pred.seed==row.seed)&(pred.arm==row.arm)]
            assert saved.date.tolist()==f.Date.iloc[ev].tolist()
            assert np.array_equal(saved.evaluable,ok)
            maxerror=max(maxerror,float(np.max(abs(pp-saved.predicted_pm25.to_numpy()[ok]))))
            assert maxerror<1e-9
            if row.new_fit:
                wp=Path(row.path).with_name(row.arm+"_weights.npz")
                zz=np.load(wp);n=len(trids);w=zz["weights"];parent=zz["parent_ids"]
                np.testing.assert_allclose(w[:n]+np.bincount(parent,weights=w[n:],minlength=n),1,rtol=0,atol=1e-14)
            y=f.PM25.to_numpy()[ev[ok]];error=pp-y
            mr=metrics[(metrics.fold==name)&(metrics.seed==row.seed)&(metrics.arm==row.arm)].iloc[0]
            for mask,k in [(np.ones(len(y),bool),"rmse_all"),(y>75,"rmse_high"),(y<=75,"rmse_clean")]:
                assert abs(np.sqrt(np.mean(error[mask]**2))-mr[k])<1e-10
    assert all(sha(p)==h for p,h in js(OUT/"protected_sources.json").items())
    dump(OUT/"independent_verification.json",dict(passed=True,bank_allocations_checked=tested,
        prediction_groups_replayed=len(ledger),max_prediction_difference=maxerror,
        original_accepted_candidates_retained=True,within_class_only=True,no_candidate_repeated=True,
        no_new_candidates=True,no_relaxed_row_gates=True,no_relaxed_bank_gates=True,
        original_sources_unchanged=True,outer_test_read=False,auditor_sha256=sha(__file__)))
    print("Allocation and prediction audit passed.",flush=True)


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run":run,"audit":audit}[sys.argv[1]]()
