"""Controlled critic-stability pilot plus actual S05 qualification and fallback."""
from pathlib import Path
import sys,json,hashlib
import run_experiment as ex
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
import seasonal_conditional_gan_20261017 as old
import patent_lipschitz_gan_20261020 as new
from full_environment_gan import FULL_NAMES,PRIMITIVES,PREDICTORS
from class_consistency_losses import APClassConsistency
from pm25_pipeline_v2 import load_frames
from evaluate_pm25_predictions_v2 import evaluate
from run_patent_core_repair_20261020 import prepare,quality

ROOT=Path(__file__).resolve().parent
PREV=ROOT/"outputs/patent_core_repair_20261020"
OUT=ROOT/"outputs/patent_lipschitz_repair_20261020"
SEEDS=[42,2026,3407]
ROUTES=["GP_phys","LP_phys","LP_no_cov"]
ATTEMPTS=64

def dump(p,v):ex.dump_json(p,v)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def test_penalties():
    norms=torch.tensor([.2,1.,1.5],requires_grad=True)
    gp=(norms-1).square()
    lp=torch.relu(norms-1).square()
    assert torch.equal(lp,torch.tensor([0.,0.,.25]))
    g=torch.autograd.grad(gp.sum(),norms,retain_graph=True)[0]
    l=torch.autograd.grad(lp.sum(),norms)[0]
    assert g[0]<0 and l[0]==0 and l[2]==g[2]
    return dict(lp_zero_below_one=True,above_one_same_penalty=True,
                gp_pushes_small_norm_up=True,lp_does_not=True)

def row_gate(raw,labels,context_ids,real_raw,previous_raw,ap):
    # Empirical support checks are method extensions, not universal physics.
    finite=np.isfinite(raw).all(1)
    span=np.maximum(np.ptp(real_raw,axis=0),1e-8)
    support=((raw>=real_raw.min(0)-1e-6*span)&(raw<=real_raw.max(0)+1e-6*span)).all(1)
    inferred=[]
    for s in range(0,len(raw),1024):
        with torch.no_grad():
            inferred.extend(ap.similarity(torch.tensor(raw[s:s+1024],dtype=torch.float32)).argmax(1).tolist())
    match=np.array(inferred)==labels
    nonnegative=(raw[:,[0,1,2,3,5,6,7,17]]>=0).all(1)
    domains=nonnegative&(raw[:,4]>=0)&(raw[:,4]<=100)&(raw[:,8]>=0)&(raw[:,8]<=1)
    delta_ref=real_raw-previous_raw
    delta_ref[:,0]=np.log1p(real_raw[:,0])-np.log1p(previous_raw[:,0])
    delta=raw-previous_raw[context_ids]
    delta[:,0]=np.log1p(np.maximum(raw[:,0],0))-np.log1p(previous_raw[context_ids,0])
    ds=np.maximum(np.ptp(delta_ref,axis=0),1e-8)
    history=((delta>=delta_ref.min(0)-1e-6*ds)&(delta<=delta_ref.max(0)+1e-6*ds)).all(1)
    return finite&support&match&domains&history,dict(finite=finite,support=support,match=match,domains=domains,history=history)

def bank_quality(raw,requested,reference,lab,ap,q,minimum,span):
    if len(raw)==0:return dict(qualified=False,n_generated=0,reason="no accepted rows")
    qa=quality(raw,requested,reference,lab,ap,q,minimum,span)
    expected=np.asarray(q);counts=np.bincount(requested,minlength=len(q))
    complete=np.array_equal(counts,expected)
    # Never evaluate an importance-weighted natural bank as complete when a
    # requested class is absent.
    real_n=np.bincount(lab,minlength=len(q));active=counts>0
    weights=real_n[requested]/counts[requested];weights=weights/weights.sum()
    mu=weights@raw;std=np.maximum(reference.std(0),1e-8)
    meanscore=float(np.max(abs(mu-reference.mean(0))/std))
    def scaled_cov(j):
        return float(weights@((raw[:,0]-mu[0])*(raw[:,j]-mu[j]))/(std[0]*std[j]))
    qa.update(natural_mean_PM_error=float(mu[0]-reference[:,0].mean()),
              natural_mean_RI_error=float(mu[20]-reference[:,20].mean()),
              environment_mean_abs_standardized_error=float(np.abs((mu-reference.mean(0))/std)[1:].mean()),
              natural_cov_DI_scaled=scaled_cov(19),natural_cov_RI_scaled=scaled_cov(20))
    qa["quality_pass"]=bool(qa["class_match_fraction"]==1. and qa["peak_exceed_count"]==0 and
                            qa["natural_cov_DI_scaled"]<=.01 and qa["natural_cov_RI_scaled"]>=-.01)
    vr=sum(real_n[c]/len(lab)*np.var(reference[lab==c,0]) for c in range(len(q)))
    vg=sum(real_n[c]/len(lab)*np.var(raw[requested==c,0]) for c in range(len(q)) if counts[c])
    ratio=float(np.sqrt(vg/max(vr,1e-12)))
    qa.update(quota_complete=bool(complete),natural_mean_max_standardized_error=meanscore,
        within_class_PM_standard_deviation_ratio=ratio,
        complete_natural_prior=bool(active.all()),
        qualified=bool(complete and qa["quality_pass"] and meanscore<=.5 and .5<=ratio<=2.))
    return qa

def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=False)
    protocol=dict(task="same_day_Changsha_environment_estimation",numeric_cap="2021-02-21",
        train_end="2018-02-21",evaluation_start="2018-03-01",evaluation_end="2019-02-28",
        seeds=SEEDS,routes=ROUTES,existing_GP_fits_reused=3,new_GAN_fits=6,
        generator_config=new.DEFAULT_CONFIG,training_changes="GP to LP critic penalty only. Generator joint physics unchanged in LP_phys.",
        no_covariance_ablation="LP_no_cov removes DI/RI covariance terms only; domain map and peak penalty stay.",
        evidence_hypothesis="Two-sided critic regularization may contribute to late-stage drift. LP may improve generated fidelity and seed stability.",
        scientific_scope="Known WGAN-LP adaptation, not claimed as new GAN invention or universal superiority.",
        citations=["https://arxiv.org/pdf/1709.08894v2",
                   "https://github.com/lukovnikov/improved_wgan_training/blob/master/gan_toy.py#L95-L110",
                   "https://arxiv.org/abs/1704.00028"],
        patent_core=["training-only AP","inverse low-frequency quotas","contiguous seven-day LSTM conditions",
                     "joint PM and environment synthesis","DI/RI soft generator constraints","peak soft loss"],
        B_trigger="unchanged .6; current B .802555 does not trigger, so augmentation arms are forced mechanism ablations",
        changes_from_patent=["WGAN-LP","previous class embedding/reconstruction/moments extensions","full20 downstream predictors",
                             "empirical sample support and history gates","natural-prior bank qualification"],
        attempts_per_slot=ATTEMPTS,selection="first eligible candidate in fixed predeclared per-slot order; no evaluation label used",
        slot0="same context and noise as previous raw probe; remaining contexts sampled within requested training AP class",
        sample_gate=["finite","exact requested AP class","primitive domains","training all21 marginal min-max support",
                     "training observed historical delta envelope, PM uses log1p"],
        bank_gate=dict(full_exact_quota=True,natural_prior_cov_tolerance=.01,
                       max_natural_mean_error_training_std=.5,within_class_PM_std_ratio=[.5,2.]),
        bank_gate_note="Empirical support thresholds are fixed quality criteria, not proof of physical validity.",
        downstream="same HGB200 with20 same-day environmental inputs; no neighbour information",
        arms="real_only; each route raw; each route qualified-policy; each route matched bootstrap-policy",
        fallback="For failed bank quality, qualified and matched-bootstrap arms use frozen real-only HGB and log zero admitted rows.",
        adoption="All seeds must qualify; qualified LP must beat real-only and matched bootstrap in overall RMSE and high RMSE >=5%, ordinary <=+1%, missed and false events not increase.",
        validation_reused=True,final_checkpoint_only=True,original_targets_unchanged=True,
        stage="single earliest-fold mechanism pilot; no all-year improvement claim")
    dump(OUT/"protocol_before_training.json",protocol)
    dump(OUT/"unit_checks.json",test_penalties())
    f,selected,info,centers,bundle,q=prepare()
    paths=[ROOT/"seasonal_conditional_gan_20261017.py",ROOT/"patent_lipschitz_gan_20261020.py",
           ROOT/"data/multicity_training_prefix_20261018/长沙.csv",ROOT/"run_patent_lipschitz_repair_20261020.py"]
    for seed in SEEDS:
        paths.extend([PREV/f"seed_{seed}/joint/model.pt",PREV/f"feature_screen_ablation/seed_{seed}/real_only_HGB.joblib",
                      PREV/f"feature_screen_ablation/seed_{seed}/GAN_joint_HGB.joblib"])
    hashes={str(p):sha(p) for p in paths};dump(OUT/"protected_sources.json",hashes)
    rawreal=f[FULL_NAMES].to_numpy(float)[7:]
    previous=f[FULL_NAMES].to_numpy(float)[6:-1]
    ap=APClassConsistency(selected,centers,info)
    np.savez_compressed(OUT/"training_bundle.npz",**{k:bundle[k] for k in ["context","real","labels","seasons","minimum","span","class_means"]},
        raw=rawreal,previous_raw=previous,quotas=q,dates=f.Date.to_numpy()[7:])
    dump(OUT/"training_reference.json",dict(selected=selected,cluster=info,primitive_names=PRIMITIVES,full_names=FULL_NAMES,
         maximum=bundle["maximum"],metadata=bundle["metadata"]))
    banks=[];models={}
    for seed in SEEDS:
        sd=OUT/f"seed_{seed}";sd.mkdir()
        prior=np.load(PREV/f"seed_{seed}/paired_generation_draws.npz")
        requested=prior["requested_labels"];ns=len(requested)
        rng=np.random.default_rng(seed+411020)
        ci=np.stack([rng.choice(np.flatnonzero(bundle["labels"]==c),ATTEMPTS,replace=True) for c in requested])
        noises=rng.normal(size=(ns,ATTEMPTS,new.DEFAULT_CONFIG["noise_dim"])).astype(np.float32)
        ci[:,0]=prior["endpoint_indices"];noises[:,0]=prior["noise"]
        labels=np.repeat(requested,ATTEMPTS)
        np.savez_compressed(sd/"fixed_generation_plan.npz",context_ids=ci,requested=requested,noise=noises)
        for route in ROUTES:
            dest=sd/route
            if route=="GP_phys":
                dest.mkdir()
                checkpoint=PREV/f"seed_{seed}/joint/model.pt"
                dump(dest/"reuse.json",dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),new_fit=False))
            else:
                print(f"TRAIN {seed} {route}",flush=True)
                new.train_generator(bundle,False,route=="LP_phys",seed,dest)
                checkpoint=dest/"model.pt"
                # Same parameter initialization/order/noise, despite distinct config.
                a=torch.load(PREV/f"seed_{seed}/joint/initial_state.pt",weights_only=False)
                b=torch.load(dest/"initial_state.pt",weights_only=False)
                assert all(torch.equal(a[k][v],b[k][v]) for k in ["generator","critic"] for v in a[k])
                with np.load(PREV/f"seed_{seed}/joint/shared_plan.npz") as a,np.load(dest/"shared_plan.npz") as b:
                    assert all(np.array_equal(a[k],b[k]) for k in a.files)
            g,mp=old.restore_generator(checkpoint);collected=[]
            flat=ci.ravel();noise=noises.reshape(-1,noises.shape[-1])
            for st in range(0,len(flat),512):
                stop=st+512;idx=flat[st:stop]
                with torch.no_grad():
                    primitive=g(torch.tensor(bundle["context"][idx]),torch.tensor(noise[st:stop]),
                        torch.tensor(labels[st:stop]),torch.tensor(bundle["seasons"][idx],dtype=torch.float32))
                    _,z=mp(primitive)
                collected.append(z.numpy())
            raw=np.concatenate(collected).astype(float)
            good,parts=row_gate(raw,labels,flat,rawreal,previous,ap)
            good2=good.reshape(ns,ATTEMPTS);has=good2.any(1);attempt=good2.argmax(1)
            selected_flat=np.flatnonzero(has)*ATTEMPTS+attempt[has]
            np.savez_compressed(dest/"all_candidates.npz",raw=raw,eligible=good,selected_flat=selected_flat,
                                **{f"pass_{k}":v for k,v in parts.items()})
            accepted=raw[selected_flat];lab=labels[selected_flat];accept_ids=flat[selected_flat]
            first=raw.reshape(ns,ATTEMPTS,21)[:,0]
            if route=="GP_phys":
                oldraw=pd.read_csv(PREV/f"seed_{seed}/joint/generated_unscreened.csv")[FULL_NAMES].to_numpy()
                assert np.max(abs(first-oldraw)/(bundle["span"]+1e-8))<1e-5
            for name,vals,cls,idx in [("raw_probe",first,requested,ci[:,0]),
                                     ("accepted",accepted,lab,accept_ids),
                                     ("matched_real",rawreal[accept_ids],lab,accept_ids)]:
                t=pd.DataFrame(vals,columns=FULL_NAMES);t["requested_class"]=cls
                t["context_endpoint"]=f.Date.to_numpy()[7:][idx];t.to_csv(dest/f"{name}.csv",index=False)
            qa=bank_quality(accepted,lab,rawreal,bundle["labels"],ap,q,bundle["minimum"],bundle["span"])
            qa.update(seed=seed,route=route,n_requested=ns,n_candidates=len(raw),
                raw_class_match_fraction=float(parts["match"].reshape(ns,ATTEMPTS)[:,0].mean()),
                raw_support_fraction=float(parts["support"].reshape(ns,ATTEMPTS)[:,0].mean()),
                slot_success_fraction=float(has.mean()),admitted_rows=len(accepted) if qa["qualified"] else 0)
            dump(dest/"qualification.json",qa);banks.append(qa);models[(seed,route)]=checkpoint
            print(f"QUALIFY {seed} {route}: accepted={len(accepted)}/{ns}, qualified={qa['qualified']}, mean={qa.get('natural_mean_max_standardized_error')}, spread={qa.get('within_class_PM_standard_deviation_ratio')}",flush=True)
    dump(OUT/"all_qualifications.json",banks)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,list)} for r in banks]).to_csv(OUT/"qualification_summary.csv",index=False)
    # Freeze the generated-bank decisions before any evaluation label is used.
    dump(OUT/"generation_complete_before_evaluation.json",dict(completed=True,new_GAN_fits=6,GP_fits_reused=3,bank_decisions_fixed=True))
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    val=ex.engineer(cs.loc[cs.Date.between("2018-03-01","2019-02-28")].copy())
    predictions=[];ledger=[];fitcount=0
    for seed in SEEDS:
        baseline_path=PREV/f"feature_screen_ablation/seed_{seed}/real_only_HGB.joblib"
        basem=joblib.load(baseline_path)
        for arm in ["real_only"]+[r+"_"+k for r in ROUTES for k in ["raw","qualified","matched"]]:
            target=OUT/f"seed_{seed}/{arm}_HGB.joblib"
            with threadpool_limits(limits=2):
                added=0;fitted=False
                if arm=="real_only":
                    model=basem;origin=str(baseline_path);reason="real-only reference"
                else:
                    route,kind=arm.rsplit("_",1)
                    qa=next(r for r in banks if r["seed"]==seed and r["route"]==route)
                    if kind!="raw" and not qa["qualified"]:
                        model=basem;origin=str(baseline_path);reason="quality failure: zero synthetic rows admitted"
                    elif route=="GP_phys" and kind=="raw":
                        origin=str(PREV/f"feature_screen_ablation/seed_{seed}/GAN_joint_HGB.joblib")
                        model=joblib.load(origin);added=int(q.sum());reason="reuse equivalent original raw probe"
                    else:
                        source=OUT/f"seed_{seed}/{route}"
                        filename={"raw":"raw_probe.csv","qualified":"accepted.csv","matched":"matched_real.csv"}[kind]
                        extra=pd.read_csv(source/filename);added=len(extra)
                        data=pd.concat([f,extra],ignore_index=True)
                        model=ex.model_factory("hgb",seed,{})
                        model.fit(data[PREDICTORS],data.PM25);joblib.dump(model,target)
                        fitcount+=1;fitted=True;origin=str(target);reason="raw diagnostic" if kind=="raw" else "qualified-bank policy"
                pred=model.predict(val[PREDICTORS])
            predictions.extend(dict(date=d,fold="2018",seed=seed,arm=arm,predicted_pm25=float(p)) for d,p in zip(val.Date,pred))
            ledger.append(dict(seed=seed,arm=arm,new_fit=fitted,training_extra_rows=added,model_path=origin,reason=reason))
    pd.DataFrame(predictions).to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"predictor_fit_ledger.csv",index=False)
    spec=dict(seeds=SEEDS,arms=["real_only"]+[r+"_"+k for r in ROUTES for k in ["raw","qualified","matched"]],
              folds=[dict(fold="2018",start="2018-03-01",end="2019-02-28")],numeric_cap="2021-02-21",
              reference_kind="provided_final_table_unknown",day_window="unknown",threshold=75.)
    dump(OUT/"evaluation_specification.json",spec)
    evaluate(OUT/"predictions.csv",PREV/"reference.csv",OUT/"evaluation",spec)
    assert all(sha(p)==h for p,h in hashes.items())
    dump(OUT/"completion.json",dict(completed=True,new_GAN_fits=6,GP_fits_reused=3,new_HGB_fits=fitcount,
                                   all_bank_decisions_train_only=True,old_sources_unchanged=True))
    print(pd.read_csv(OUT/"evaluation/mean_seed_metrics.csv").to_string(index=False),flush=True)

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
