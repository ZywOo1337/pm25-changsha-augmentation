"""Join the spatial information branch to the patent GAN branch, fixed protocol."""
from pathlib import Path
import sys,json,hashlib,shutil,time
import run_experiment as ex
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from pm25_pipeline_v2 import load_frames,daily_dates,ENV
from evaluate_pm25_predictions_v2 import evaluate
from full_environment_gan import FULL_NAMES,PRIMITIVES,PREDICTORS
from physics import exact_quotas
from class_consistency_losses import APClassConsistency
from run_patent_lipschitz_repair_20261020 import row_gate,bank_quality
from run_patent_anchor_mass_20261020 import anchor_weights
import patent_lipschitz_gan_20261020 as old
import patent_regional_gan_20261020 as gan
import torch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs/patent_regional_bridge_20261020"
CORE=ROOT/"outputs/patent_core_repair_20261020"
LP=ROOT/"outputs/patent_lipschitz_repair_20261020"
SEEDS=[42,2026,3407]
FOLDS=[("2018","2018-02-21","2018-03-01","2019-02-28"),
       ("2019","2019-02-21","2019-03-01","2020-02-29"),
       ("2020","2020-02-22","2020-03-01","2021-02-21")]
NEIGH=["XT_same_day_PM","ZZ_same_day_PM"]
COLS=PREDICTORS+NEIGH
ARMS=["E20_reference","N22_direct","N22_residual","G_off","G_on","D_off","D_on"]
def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def dump(p,v):ex.dump_json(p,v)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(s):print(s,flush=True)

def frames():
    src=load_frames(ROOT/"data/multicity_training_prefix_20261018")
    f=ex.engineer(src["长沙"].copy()).reset_index(drop=True)
    dates=daily_dates(f.Date)
    assert np.all(np.diff(dates)==np.timedelta64(1,"D"))
    changes=[]
    for name,city in zip(NEIGH,["湘潭","株洲"]):
        assert src[city].Date.tolist()==f.Date.tolist()
        before=src[city].PM25.to_numpy(float)
        for i in np.flatnonzero(before<0):
            changes.append(dict(date=f.Date.iloc[i],city=city,raw=float(before[i]),input=0.))
        f[name]=np.maximum(before,0.)
    # Input projection only: never change Changsha reference target.
    assert np.array_equal(f.PM25.to_numpy(),src["长沙"].PM25.to_numpy())
    assert np.isfinite(f[FULL_NAMES+NEIGH]).all().all()
    return f,changes

def prepare_fold(f,fold,end):
    tr=f[f.Date<=end].copy().reset_index(drop=True)
    a=CORE/f"audit_fold_{fold}"
    lab=pd.read_csv(a/"training_labels.csv")
    assert lab.date.tolist()==tr.Date.tolist()
    info=read(a/"AP.json");selected=read(a/"selection.json")["selected"]
    centers=pd.read_csv(a/"centers.csv")
    raw=tr[FULL_NAMES].to_numpy(float)
    lo=raw.min(0);span=np.maximum(np.ptp(raw,axis=0),1e-8)
    z=((raw-lo)/span).astype(np.float32)
    labels=lab.label.to_numpy(int)[7:]
    means=np.stack([z[7:,:18][labels==c].mean(0) for c in range(len(info["counts"]))])
    regional=tr[NEIGH].to_numpy(float);rlo=regional.min(0);rs=np.maximum(np.ptp(regional,axis=0),1e-8)
    context=np.stack([z[i-7:i,:18] for i in range(7,len(tr))])
    bundle=dict(context=context,real=z[7:],labels=labels,regional=((regional[7:]-rlo)/rs).astype(np.float32),
        minimum=lo,span=span,maximum=float(raw[:,0].max()),class_means=means,
        primitive_names=PRIMITIVES,full_names=FULL_NAMES,
        metadata=dict(fold=fold,train_end=end,numeric_cap="2021-02-21",task="same_day_estimation",
            conditioning_names=NEIGH,regional_minimum=rlo.tolist(),regional_span=rs.tolist(),
            class_labels_only_for_augmentation=True,reference_kind="provided_final_table_unknown"))
    q=exact_quotas(info["counts"],int(np.floor(.3*len(tr))))
    assert not info["expansion_triggered"]
    return tr,bundle,raw[7:],raw[6:-1],q,APClassConsistency(selected,centers,info),info

def generate(seed,fold,bundle,real,prev,q,ap,train,regional_on,ci,noise,requested):
    route="on" if regional_on else "off"
    dest=OUT/f"fold_{fold}/seed_{seed}/{route}";dest.mkdir(parents=True)
    reuse=fold=="2018" and not regional_on
    if reuse:
        cp=LP/f"seed_{seed}/LP_phys/model.pt"
        g,m=old.restore_generator(cp)
        dump(dest/"reuse.json",dict(path=str(cp),sha256=sha(cp),new_GAN_fits=0))
    else:
        gan.train_generator(bundle,regional_on,True,seed,dest)
        cp=dest/"model.pt";g,m=gan.restore_generator(cp)
    ids=ci.ravel();labels=np.repeat(requested,64);zs=noise.reshape(-1,noise.shape[-1])
    raw=[]
    for s in range(0,len(ids),512):
        ix=ids[s:s+512]
        with torch.no_grad():
            primitive=g(torch.tensor(bundle["context"][ix]),torch.tensor(zs[s:s+512]),
                        torch.tensor(labels[s:s+512]),torch.tensor(bundle["regional"][ix]))
            _,v=m(primitive)
        raw.append(v.numpy())
    raw=np.concatenate(raw).astype(float)
    good,parts=row_gate(raw,labels,ids,real,prev,ap)
    regions=train[NEIGH].to_numpy(float)[7:]
    b=regions.mean(1);residual=real[:,0]-b
    fake_r=raw[:,0]-b[ids]
    tol=1e-6*max(np.ptp(residual),1e-8)
    parts["regional_residual_support"]=(fake_r>=residual.min()-tol)&(fake_r<=residual.max()+tol)
    good &= parts["regional_residual_support"]
    grid=good.reshape(len(requested),64);has=grid.any(1)
    pick=np.flatnonzero(has)*64+grid.argmax(1)[has]
    idx=ids[pick];accepted=raw[pick];lab=labels[pick]
    qa=bank_quality(accepted,lab,real,bundle["labels"],ap,q,bundle["minimum"],bundle["span"])
    qa.update(fold=fold,seed=seed,route=route,checkpoint=str(cp),checkpoint_sha256=sha(cp),
              reused=reuse,n_requested=len(requested),n_candidates=len(raw))
    # Conditional dependence check adds information not guaranteed by DI/RI signs.
    if len(idx):
        nr=np.bincount(bundle["labels"],minlength=len(q));nf=np.bincount(lab,minlength=len(q))
        w=nr[lab]/nf[lab];w=w/w.sum()
        stdy=max(real[:,0].std(),1e-8);stdb=max(b.std(),1e-8)
        target_cov=np.mean((real[:,0]-real[:,0].mean())*(b-b.mean()))/(stdy*stdb)
        gen_cov=np.sum(w*(accepted[:,0]-w@accepted[:,0])*(b[idx]-w@b[idx]))/(stdy*stdb)
        qa.update(regional_covariance_reference=float(target_cov),regional_covariance_generated=float(gen_cov),
                  regional_covariance_absolute_error=float(abs(gen_cov-target_cov)))
        qa["qualified"]=bool(qa["qualified"] and abs(gen_cov-target_cov)<=.20)
    else:qa["qualified"]=False
    qa["admitted_rows"]=len(idx) if qa["qualified"] else 0
    for name,vals in [("accepted",accepted),("matched_real",real[idx])]:
        t=pd.DataFrame(vals,columns=FULL_NAMES)
        t[NEIGH]=regions[idx];t["context_endpoint"]=train.Date.to_numpy()[7:][idx]
        t["parent_index"]=idx+7;t["requested_class"]=lab
        t.to_csv(dest/f"{name}.csv",index=False)
    np.savez_compressed(dest/"all_candidates.npz",raw=raw,eligible=good,selected_flat=pick,
        **{f"pass_{k}":v for k,v in parts.items()})
    dump(dest/"qualification.json",qa)
    log(f"BANK fold={fold} seed={seed} {route} {len(idx)}/{len(requested)} qualified={qa['qualified']}")
    return qa

def run():
    OUT.mkdir(exist_ok=False)
    dump(OUT/"protocol_before_training.json",dict(
        task="same-day Changsha estimation, not advance forecast",numeric_cap="2021-02-21",folds=FOLDS,seeds=SEEDS,
        hypothesis="Local-only GAN branch discards observed regional state. Conditioning both G/D on current neighbour PM may preserve the joint spatial relationship and improve augmentation beyond same-input controls.",
        primary="G_on versus N22_residual and D_on; paired conditional contrast G_on versus G_off",
        controls=dict(E20_reference="reuse full20 local-only HGB",
            N22_direct="same HGB, add2 clipped neighbour PM inputs, direct target",
            N22_residual="same22 inputs, y minus mean of2 clipped neighbour PM; add mean at inference",
            G_off="joint LP GAN without regional condition, plus paired regional-support qualification",
            G_on="same architecture and loss,2-channel observed regional condition in both G and D",
            D_off="corresponding real parent duplicate control for G_off",
            D_on="corresponding real parent duplicate control for G_on"),
        predictor="same200 HGB,15leaves,lr.05,L2=1; no tuning/early stopping; real+qualified derivatives weighted 1/(1+k_parent)",
        generator=gan.DEFAULT_CONFIG,new_GAN_fits=15,reused_GAN_fits=3,
        initialization="on/off equal parameters and initial tensors, orders, noise and dropout; 2018off algebraically reuse saved LP season_off",
        fixed_generation="64 attempts per inverse-quota slot, natural-context endpoint in same AP class, shared on/off noise; first eligible",
        qualification="previous complete-quota/domain/AP/support/history/DI-RI/natural-mean/within-PM-spread gates plus training residual min-max and normalized regional covariance error<=.20",
        fallback="entire failed bank falls back to fixed N22_residual; zero synthetic rows admitted",
        negative_neighbour_PM="project each negative input to0; record rows; Changsha targets unchanged; frozen C used only as separate historic comparator",
        patent_retained="train AP, inverse low-frequency quotas, seven-day LSTM, joint PM/environment generation, DI/RI softloss and peak softloss",
        original_trigger="B<.6 unchanged; all3folds fail to trigger. Augmentation is forced mechanism ablation, not strict original method.",
        extension="same-day regional conditioning, residual predictor, sample support gates and parent mass weighting",
        scientific_attribution="standard conditional GAN, https://arxiv.org/abs/1411.1784 ; WGAN-LP, https://arxiv.org/abs/1709.08894",
        RI_limit="NO2+MDA8 proxy; covariance sign is statistical preference, not conservation/kinetics.",
        criteria="No automatic deployment. GAN claim needs all9 bank qualifications; each seed pooled all/high improve versus N22_residual and D_on, high>=5%, ordinary<=1% increase, missed/false not increase. All9 highest-event and global-max dates must match to call peaks solved.",
        data_limits="Historical folds reused repeatedly; exploratory, upstream CTGAN provenance unknown; no postcap numbers, no original target replacement, no curve shift.",
        no_season_condition=True,no_future_environment=True,original_targets_unchanged=True))
    sources=[ROOT/"patent_regional_gan_20261020.py",ROOT/"run_patent_regional_bridge_20261020.py",
             ROOT/"patent_lipschitz_gan_20261020.py",ROOT/"run_patent_lipschitz_repair_20261020.py",
             ROOT/"run_patent_anchor_mass_20261020.py",ROOT/"pm25_pipeline_v2.py"]
    sources += list((ROOT/"data/multicity_training_prefix_20261018").glob("*.csv"))
    sources += [LP/f"seed_{s}/LP_phys/model.pt" for s in SEEDS]
    hashes={str(p):sha(p) for p in sources};dump(OUT/"protected_sources.json",hashes)
    snap=OUT/"code_snapshot";snap.mkdir()
    for p in sources:
        if p.suffix==".py":shutil.copyfile(p,snap/p.name)
    f,changes=frames();dump(OUT/"input_projection_log.json",changes)
    # All training decisions and generation complete before new scoring begins.
    banks=[];foldstates={}
    for fold,end,start,stop in FOLDS:
        tr,bundle,real,prev,q,ap,info=prepare_fold(f,fold,end)
        fd=OUT/f"fold_{fold}";fd.mkdir()
        dump(fd/"training_metadata.json",dict(metadata=bundle["metadata"],AP=info,quotas=q.tolist(),
             primitive_names=PRIMITIVES,full_names=FULL_NAMES,maximum=bundle["maximum"]))
        np.savez_compressed(fd/"training_bundle.npz",**{k:bundle[k] for k in [
            "context","real","labels","regional","minimum","span","class_means"]},
            raw=real,previous=prev,quotas=q,dates=tr.Date.to_numpy()[7:].astype(str),
            regions=tr[NEIGH].to_numpy()[7:])
        foldstates[fold]=tr
        for seed in SEEDS:
            sd=fd/f"seed_{seed}";sd.mkdir()
            requested=np.repeat(np.arange(len(q)),q)
            if fold=="2018":
                with np.load(LP/f"seed_{seed}/fixed_generation_plan.npz") as z:
                    ci=z["context_ids"];noise=z["noise"]
                    np.testing.assert_array_equal(z["requested"],requested)
            else:
                rng=np.random.default_rng(seed+411020)
                ci=np.stack([rng.choice(np.flatnonzero(bundle["labels"]==c),64,replace=True) for c in requested])
                noise=rng.normal(size=(len(requested),64,8)).astype(np.float32)
            np.savez_compressed(sd/"fixed_generation_plan.npz",context_ids=ci,noise=noise,requested=requested)
            for active in [False,True]:
                banks.append(generate(seed,fold,bundle,real,prev,q,ap,tr,active,ci,noise,requested))
            a=(LP/f"seed_{seed}/LP_phys" if fold=="2018" else sd/"off")
            sa=torch.load(a/"initial_state.pt",weights_only=False)
            sb=torch.load(sd/"on/initial_state.pt",weights_only=False)
            assert all(torch.equal(sa[k][v],sb[k][v]) for k in ["generator","critic"] for v in sa[k])
            with np.load(a/"shared_plan.npz") as x,np.load(sd/"on/shared_plan.npz") as y:
                assert all(np.array_equal(x[k],y[k]) for k in x.files)
    dump(OUT/"all_qualifications.json",banks)
    dump(OUT/"generation_complete_before_scoring.json",dict(complete=True,new_GAN_fits=15,reused_GAN_fits=3))
    pred=[];refs=[];ledger=[]
    for fold,end,start,stop in FOLDS:
        tr=foldstates[fold];val=f[f.Date.between(start,stop)].copy()
        ref=[dict(date=d,fold=fold,reference_pm25=float(v)) for d,v in zip(val.Date,val.PM25)];refs+=ref
        for seed in SEEDS:
            sd=OUT/f"fold_{fold}/seed_{seed}"
            fitted={}
            for arm in ARMS:
                fit=True;added=0;weights=np.ones(len(tr));data=tr;decoder=arm!="N22_direct" and arm!="E20_reference"
                if arm=="E20_reference":
                    path=(CORE/f"feature_screen_ablation/seed_{seed}/real_only_HGB.joblib" if fold=="2018" else
                          CORE/f"feature_screen_all_folds/fold_{fold}/seed_{seed}/full_environment_HGB.joblib")
                    m=joblib.load(path);fit=False;columns=PREDICTORS;reason="frozen local20"
                else:
                    columns=COLS;path=sd/f"{arm}.joblib";reason="real-only"
                    if arm.startswith(("G_","D_")):
                        route=arm.split("_")[1];bank=sd/route;qa=read(bank/"qualification.json")
                        if not qa["qualified"]:
                            m=fitted["N22_residual"];path=sd/"N22_residual.joblib";fit=False;reason="failed bank, fallback"
                        else:
                            extra=pd.read_csv(bank/("accepted.csv" if arm.startswith("G_") else "matched_real.csv"),float_precision="round_trip")
                            ids=extra.parent_index.to_numpy(int)
                            assert np.array_equal(tr.Date.to_numpy()[ids],extra.context_endpoint)
                            np.testing.assert_array_equal(extra[NEIGH],tr[NEIGH].to_numpy()[ids])
                            weights,copies=anchor_weights(len(tr),ids)
                            data=pd.concat([tr,extra],ignore_index=True);added=len(extra)
                            np.savez_compressed(sd/f"{arm}_weights.npz",weights=weights,parent_ids=ids)
                            reason="qualified matched conditional augmentation" if arm.startswith("G_") else "matched duplicate"
                    if fit:
                        target=data.PM25.to_numpy()-data[NEIGH].mean(axis=1).to_numpy() if decoder else data.PM25.to_numpy()
                        with threadpool_limits(limits=2):
                            m=ex.model_factory("hgb",seed,{})
                            m.fit(data[columns],target,sample_weight=weights)
                        joblib.dump(m,path)
                with threadpool_limits(limits=2):p=m.predict(val[columns])
                if decoder:p=p+val[NEIGH].mean(axis=1).to_numpy()
                # Common output floor for newly fitted N22 models; old E20 unchanged.
                if arm!="E20_reference":p=np.maximum(p,0.)
                pred.extend(dict(date=d,fold=fold,seed=seed,arm=arm,predicted_pm25=float(y)) for d,y in zip(val.Date,p))
                ledger.append(dict(fold=fold,seed=seed,arm=arm,new_fit=fit,added_rows=added,
                                   path=str(path),model_sha256=sha(path),residual_decoder=decoder,reason=reason))
                fitted[arm]=m
    pd.DataFrame(pred).to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(refs).to_csv(OUT/"reference.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"fit_ledger.csv",index=False)
    spec=dict(seeds=SEEDS,arms=ARMS,folds=[dict(fold=x,start=s,end=e) for x,_,s,e in FOLDS],
        numeric_cap="2021-02-21",reference_kind="provided_final_table_unknown",day_window="unknown",threshold=75.)
    dump(OUT/"evaluation_specification.json",spec)
    evaluate(OUT/"predictions.csv",OUT/"reference.csv",OUT/"evaluation",spec)
    assert all(sha(p)==h for p,h in hashes.items())
    dump(OUT/"completion.json",dict(completed=True,new_GAN_fits=15,reused_GAN_fits=3,
        new_HGB_fits=sum(r["new_fit"] for r in ledger),source_hashes_unchanged=True))
    log(pd.read_csv(OUT/"evaluation/mean_seed_metrics.csv").to_string(index=False))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");torch.set_num_threads(1);run()
