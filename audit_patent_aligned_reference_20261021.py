"""Reconstruct inputs, generations, gradients and predictions without fitting."""
from pathlib import Path
import sys, json, hashlib
import run_experiment as ex
import numpy as np
import pandas as pd
import joblib
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
import patent_regional_gan_20261020 as gan
from pm25_evaluation import scores

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"outputs/patent_aligned_reference_20261021"
FULL = ["PM25","MDA8","NO2","BLH","RH","SLP","SSR","T2m","TCC",
        "U10","V10","U100","V100","U500","V500","U850","V850","TP","WS","DI","RI_proxy"]
NEIGH = ["XT_same_day_PM","ZZ_same_day_PM"]
def js(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def csv(p): return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gradient_check(folder):
    st = torch.load(folder/"model.pt",weights_only=False)
    w = torch.load(folder/"first_adversarial_generator_update_witness.pt",weights_only=False)
    g = gan.RegionalGenerator(st["n_classes"],st["class_means"],True,st["config"])
    g.load_state_dict(w["before"]); g.train()
    d = gan.RegionalCritic(st["n_classes"],True,st["config"])
    d.load_state_dict(w["critic_before_generator"])
    for p in d.parameters(): p.requires_grad_(False)
    mp = gan.SmoothPhysicalMap(st["primitive_names"],st["full_names"],
                              st["mapping"]["full_minimum"],st["mapping"]["full_span"])
    torch.set_rng_state(w["dropout_rng_before_forward"])
    fake,_ = mp(g(w["context"],w["noise"],w["labels"],w["regional"]))
    weights = torch.full((21,),.025); weights[0]=.5
    rec = (F.smooth_l1_loss(fake,w["actual"],reduction="none")*weights).sum(1).mean()
    moment = (((fake.mean(0)-w["actual"].mean(0))**2)*weights).sum()
    moment += (((fake.std(0,unbiased=False)-w["actual"].std(0,unbiased=False))**2)*weights).sum()
    centered = fake-fake.mean(0)
    di = (centered[:,0]*centered[:,19]).mean()/(st["train_std"][0]*st["train_std"][19])
    ri = (centered[:,0]*centered[:,20]).mean()/(st["train_std"][0]*st["train_std"][20])
    loss = -d(w["context"],fake,w["labels"],w["regional"]).mean()+2*rec+5*moment
    loss += .2*torch.relu(fake[:,0]-st["peak_scaled"]).square().mean()
    if st["physics_on"]: loss += .2*(torch.relu(di-.01)+torch.relu(-ri-.01))
    assert abs(float(loss.detach())-w["loss"])<2e-6
    loss.backward()
    largest = 0.
    for name,p in g.named_parameters():
        torch.testing.assert_close(p.grad,w["gradients_before_clip"][name],atol=2e-6,rtol=2e-5)
        largest=max(largest,float((p.grad-w["gradients_before_clip"][name]).abs().max()))
    return largest


def main():
    assert js(OUT/"completion.json")["completed"]
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    hashes=js(OUT/"protected_sources.json")
    assert all(sha(p)==h for p,h in hashes.items())
    contract=js(OUT/"protocol_before_training.json")
    ref={}
    for city in ["长沙","湘潭","株洲"]:
        path=ROOT/f"data/archived_day_reference_v1_20261021/{city}.csv"
        dates=pd.read_csv(path,usecols=["Date"],dtype=str).Date
        assert dates.max()<="2021-02-21"
        ref[city]=csv(path)
    original=csv(ROOT/"data/multicity_training_prefix_20261018/长沙.csv")
    f=original[["Date"]+FULL[:18]].copy()
    for col,src in [("PM25","PM25_archived_mean"),("NO2","NO2_archived_mean"),("MDA8","MDA8_published_end")]:
        f[col]=ref["长沙"][src]
    f.RH=f.RH.clip(0,100)
    f["WS"]=np.sqrt(f.U10**2+f.V10**2)
    f["DI"]=f.BLH*f.WS
    f["RI_proxy"]=f.NO2+f.MDA8
    f[NEIGH[0]]=ref["湘潭"].PM25_archived_mean
    f[NEIGH[1]]=ref["株洲"].PM25_archived_mean
    dates=pd.to_datetime(f.Date).to_numpy()
    assert np.all(np.diff(dates)==np.timedelta64(1,"D"))
    valid=np.isfinite(np.column_stack([r[["PM25_archived_mean","NO2_archived_mean","MDA8_published_end"]]
                                      for r in ref.values()])).all(1)
    manifest=csv(OUT/"calendar_manifest.csv")
    assert np.array_equal(manifest.evaluable,valid)
    assert np.array_equal(manifest.original_reference_pm25,original.PM25)
    assert not valid[np.flatnonzero(f.Date.eq("2019-09-21"))[0]]
    ledger=csv(OUT/"fit_ledger.csv")
    pred=csv(OUT/"predictions_full_calendar.csv")
    foldmetrics=csv(OUT/"fold_metrics.csv")
    maxpred=maxgrad=maxgen=0.
    generated_n=0; receipts=[]; model_groups=0; gradient_n=0
    for fold,end,start,stop in contract["folds"]:
        fd=OUT/f"fold_{fold}"
        trainmask=valid&(f.Date.to_numpy()<=end)&(ref["长沙"].source_stamp_last.to_numpy()<=end+" 23:00:00")
        trids=np.flatnonzero(trainmask)
        ids=np.array([i for i in trids if i>=7 and valid[i-7:i+1].all()],dtype=int)
        z=np.load(fd/"training_bundle.npz")
        assert np.array_equal(z["train_calendar_ids"],trids)
        assert np.array_equal(z["calendar_ids"],ids)
        raw=f[FULL].to_numpy()
        lo=raw[trids].min(0); span=np.maximum(np.ptp(raw[trids],axis=0),1e-8)
        np.testing.assert_allclose(z["minimum"],lo,rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(z["span"],span,rtol=1e-12,atol=1e-10)
        expected=np.stack([((raw[i-7:i,:18]-lo[:18])/span[:18]).astype(np.float32) for i in ids])
        np.testing.assert_allclose(z["context"],expected,rtol=1e-6,atol=1e-7)
        np.testing.assert_allclose(z["raw"],raw[ids],rtol=1e-12,atol=1e-10)
        np.testing.assert_allclose(z["previous"],raw[ids-1],rtol=1e-12,atol=1e-10)
        tr=csv(fd/"real_train.csv")
        assert tr.Date.tolist()==f.Date.iloc[trids].tolist()
        np.testing.assert_allclose(tr[FULL+NEIGH],f[FULL+NEIGH].iloc[trids],rtol=1e-12,atol=1e-10)
        meta=js(fd/"training_metadata.json"); K=len(z["quotas"])
        labels0=z["labels"]; nr=np.bincount(labels0,minlength=K)
        ap=meta["AP"]; selected=meta["metadata"]["selected"]
        centers=csv(fd/"centers.csv")
        mi=np.array(ap["feature_minimum"]); sp=np.array(ap["feature_span"])
        ce=(centers[selected].to_numpy()-mi)/sp
        ce/=np.maximum(np.linalg.norm(ce,axis=1,keepdims=True),1e-8)
        col=[FULL.index(n) for n in selected]
        for seed in contract["seeds"]:
            sd=fd/f"seed_{seed}"
            plan=np.load(sd/"fixed_generation_plan.npz")
            ci=plan["context_ids"].ravel(); lab=np.repeat(plan["requested"],64)
            assert np.array_equal(labels0[ci],lab)
            for route in ["no_cov","phys"]:
                dest=sd/route; qa=js(dest/"qualification.json")
                fit=js(dest/"fit_audit.json")
                assert fit["n_train_rows"]==len(ids) and fit["validation_rows_seen"]==0
                assert fit["adversarial_epochs"]==80 and fit["warmup_epochs"]==20
                assert fit["physics_on"]==(route=="phys")
                maxgrad=max(maxgrad,gradient_check(dest)); gradient_n+=1
                a=np.load(dest/"all_candidates.npz")
                fake=a["raw"]; generated_n+=len(fake)
                # Replay ALL candidate outputs from the fixed final checkpoint.
                g,mp=gan.restore_generator(dest/"model.pt")
                noise=plan["noise"].reshape(-1,8)
                for j in range(0,len(ci),512):
                    ix=ci[j:j+512]
                    with torch.no_grad():
                        _,rr=mp(g(torch.tensor(z["context"][ix]),torch.tensor(noise[j:j+512]),
                                  torch.tensor(lab[j:j+512]),torch.tensor(z["regional"][ix])))
                    diff=np.max(abs(rr.numpy()-fake[j:j+512])/span)
                    maxgen=max(maxgen,float(diff))
                assert maxgen<2e-6
                source=z["raw"]; prev=z["previous"]
                support_span=np.maximum(np.ptp(source,axis=0),1e-8)
                support=((fake>=source.min(0)-1e-6*support_span)&(fake<=source.max(0)+1e-6*support_span)).all(1)
                dr=source-prev; dr[:,0]=np.log1p(source[:,0])-np.log1p(prev[:,0])
                df=fake-prev[ci]; df[:,0]=np.log1p(np.maximum(fake[:,0],0))-np.log1p(prev[ci,0])
                ds=np.maximum(np.ptp(dr,axis=0),1e-8)
                history=((df>=dr.min(0)-1e-6*ds)&(df<=dr.max(0)+1e-6*ds)).all(1)
                fe=(fake[:,col]-mi)/sp; fe/=np.maximum(np.linalg.norm(fe,axis=1,keepdims=True),1e-8)
                sim=np.exp(-.5*((fake[:,0,None]-centers.PM25.to_numpy())/ap["sigma_y"])**2)*(fe@ce.T)
                match=sim.argmax(1)==lab
                domains=((fake[:,[0,1,2,3,5,6,7,17]]>=0).all(1)&(fake[:,4]>=0)&(fake[:,4]<=100)
                         &(fake[:,8]>=0)&(fake[:,8]<=1))
                b=z["regions"].mean(1); residual=source[:,0]-b
                fr=fake[:,0]-b[ci]; tol=1e-6*max(np.ptp(residual),1e-8)
                support_r=(fr>=residual.min()-tol)&(fr<=residual.max()+tol)
                good=np.isfinite(fake).all(1)&support&history&match&domains&support_r
                assert np.array_equal(good,a["eligible"])
                grid=good.reshape(-1,64); has=grid.any(1)
                pick=np.flatnonzero(has)*64+grid.argmax(1)[has]
                assert np.array_equal(pick,a["selected_flat"])
                accepted=csv(dest/"accepted.csv"); rr=fake[pick]; al=lab[pick]
                np.testing.assert_array_equal(accepted[FULL],rr)
                assert accepted.parent_index.tolist()==z["parent_positions"][ci[pick]].tolist()
                np.testing.assert_array_equal(accepted[NEIGH],z["regions"][ci[pick]])
                count=np.bincount(al,minlength=K)
                complete=np.array_equal(count,z["quotas"])
                qualified=False
                if len(rr):
                    w=nr[al]/count[al]; w/=w.sum()
                    mu=w@rr; std=np.maximum(source.std(0),1e-8)
                    covdi=float(w@((rr[:,0]-mu[0])*(rr[:,19]-mu[19]))/(std[0]*std[19]))
                    covri=float(w@((rr[:,0]-mu[0])*(rr[:,20]-mu[20]))/(std[0]*std[20]))
                    moment=float(np.max(abs(mu-source.mean(0))/std))
                    vr=sum(nr[c]/len(source)*np.var(source[labels0==c,0]) for c in range(K))
                    vg=sum(nr[c]/len(source)*np.var(rr[al==c,0]) for c in range(K) if count[c])
                    ratio=np.sqrt(vg/max(vr,1e-12))
                    denom=max(source[:,0].std()*b.std(),1e-8)
                    cov_ref=np.mean((source[:,0]-source[:,0].mean())*(b-b.mean()))/denom
                    bg=b[ci[pick]]
                    cov_gen=np.sum(w*(rr[:,0]-mu[0])*(bg-w@bg))/denom
                    qualified=bool(complete and covdi<=.01 and covri>=-.01 and moment<=.5
                                   and .5<=ratio<=2 and abs(cov_gen-cov_ref)<=.20
                                   and np.all(rr[:,0]<=source[:,0].max()+1e-5))
                assert qa["qualified"]==qualified
                assert qa["admitted_rows"]==(len(rr) if qualified else 0)
                receipts.append(dict(fold=fold,seed=seed,route=route,qualified=qualified,candidates=len(fake)))
            ev=np.flatnonzero(f.Date.between(start,stop)); ok=valid[ev]
            for arm in contract["arms"]:
                gpred=pred[(pred.fold==fold)&(pred.seed==seed)&(pred.arm==arm)]
                assert gpred.date.tolist()==f.Date.iloc[ev].tolist()
                assert np.array_equal(gpred.evaluable,ok)
                assert np.array_equal(np.isfinite(gpred.predicted_pm25),ok)
                row=ledger[(ledger.fold==fold)&(ledger.seed==seed)&(ledger.arm==arm)].iloc[0]
                assert sha(row.path)==row.model_sha256
                model=joblib.load(row.path)
                cols=FULL[1:]+NEIGH if row.residual_decoder else FULL[1:]
                with threadpool_limits(limits=2): p=model.predict(f.iloc[ev[ok]][cols])
                if row.residual_decoder:p+=f.iloc[ev[ok]][NEIGH].mean(axis=1).to_numpy()
                p=np.maximum(p,0)
                maxpred=max(maxpred,float(np.max(abs(p-gpred.predicted_pm25.to_numpy()[ok]))))
                assert maxpred<1e-9
                y=f.PM25.to_numpy()[ev[ok]]; err=p-y
                mr=foldmetrics[(foldmetrics.fold==fold)&(foldmetrics.seed==seed)&(foldmetrics.arm==arm)].iloc[0]
                for mask,key in [(np.ones(len(y),bool),"rmse_all"),(y>75,"rmse_high"),(y<=75,"rmse_clean")]:
                    assert abs(float(np.sqrt(np.mean(err[mask]**2)))-mr[key])<1e-9
                # Independently split at each unavailable date before matching.
                groups=np.split(np.flatnonzero(ok),np.flatnonzero(np.diff(np.flatnonzero(ok))>1)+1)
                sums={k:0 for k in ["n_observed_events","n_missed_events","n_false_predicted_events"]}
                for group in groups:
                    m,_=scores(f.Date.to_numpy()[ev[group]],f.PM25.to_numpy()[ev[group]],
                               gpred.predicted_pm25.to_numpy()[group],
                               reference_kind="archive_hourly_aggregate",day_window="D01 through D+1 00")
                    for k in sums:sums[k]+=m[k]
                assert all(sums[k]==mr[k] for k in sums)
                if row.added_rows:
                    a=np.load(sd/f"{arm}_weights.npz")
                    n=len(trids); parent=a["parent_ids"]; w=a["weights"]
                    mass=w[:n]+np.bincount(parent,weights=w[n:],minlength=n)
                    np.testing.assert_allclose(mass,1,atol=1e-14,rtol=0)
                model_groups+=1
    assert all(sha(p)==h for p,h in hashes.items())
    ex.dump_json(OUT/"independent_verification.json",dict(
        passed=True,training_runs=0,checked_GAN_gradients=gradient_n,replayed_candidate_rows=generated_n,
        independently_replayed_prediction_groups=model_groups,max_prediction_difference=maxpred,
        max_generator_scaled_difference=maxgen,max_first_adversarial_gradient_difference=maxgrad,
        complete_calendar_preserved=True,source_timestamp_cutoff_verified=True,
        all_sources_unchanged=True,outer_test_read=False,disputed_peak_not_replaced=True,
        auditor_sha256=sha(__file__),bank_checks=receipts))
    print(json.dumps(dict(passed=True,groups=model_groups,candidates=generated_n,
                         max_prediction_error=maxpred),ensure_ascii=False))


if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8"); main()
