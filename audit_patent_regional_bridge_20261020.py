"""Independent numerical checks; no model fitting or threshold selection."""
import sys,json
from pathlib import Path
import run_experiment as ex
import numpy as np,pandas as pd,torch,joblib
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from pm25_pipeline_v2 import load_frames,ENV,daily_dates
import patent_regional_gan_20261020 as gan
import patent_lipschitz_gan_20261020 as old
from run_patent_regional_bridge_20261020 import OUT,CORE,LP,ROOT,FOLDS,SEEDS,NEIGH,sha

NAMES=["PM25"]+ENV
def js(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def csv(p):return pd.read_csv(p,float_precision="round_trip",dtype={"fold":str})
def dump(p,v):ex.dump_json(p,v)

def gradient_check(folder,state,active):
    w=torch.load(folder/"first_adversarial_generator_update_witness.pt",weights_only=False)
    g=gan.RegionalGenerator(state["n_classes"],state["class_means"],active,state["config"])
    g.load_state_dict(w["before"]);g.train()
    d=gan.RegionalCritic(state["n_classes"],active,state["config"])
    d.load_state_dict(w["critic_before_generator"])
    for p in d.parameters():p.requires_grad_(False)
    m=gan.SmoothPhysicalMap(state["primitive_names"],state["full_names"],
        state["mapping"]["full_minimum"],state["mapping"]["full_span"])
    torch.set_rng_state(w["dropout_rng_before_forward"])
    fake,_=m(g(w["context"],w["noise"],w["labels"],w["regional"]))
    weights=torch.full((21,),.025);weights[0]=.5
    rec=(F.smooth_l1_loss(fake,w["actual"],reduction="none")*weights).sum(1).mean()
    moments=(((fake.mean(0)-w["actual"].mean(0))**2)*weights).sum()
    moments+=(((fake.std(0,unbiased=False)-w["actual"].std(0,unbiased=False))**2)*weights).sum()
    centered=fake-fake.mean(0)
    di=(centered[:,0]*centered[:,19]).mean()/(state["train_std"][0]*state["train_std"][19])
    ri=(centered[:,0]*centered[:,20]).mean()/(state["train_std"][0]*state["train_std"][20])
    loss=-d(w["context"],fake,w["labels"],w["regional"]).mean()+2*rec+5*moments
    loss+=.2*torch.relu(fake[:,0]-state["peak_scaled"]).square().mean()
    loss+=.2*(torch.relu(di-.01)+torch.relu(-ri-.01))
    assert abs(float(loss.detach())-w["loss"])<2e-6
    loss.backward();err=0.
    for name,p in g.named_parameters():
        err=max(err,float((p.grad-w["gradients_before_clip"][name]).abs().max()))
        torch.testing.assert_close(p.grad,w["gradients_before_clip"][name],atol=2e-6,rtol=2e-5)
    # Ensure regional input actually reaches both networks. This tests the path,
    # not the scientific claim that conditioning has improved the data.
    g.eval();d.eval()
    region=w["regional"].detach().clone().requires_grad_(True)
    pred=g(w["context"],w["noise"],w["labels"],region)
    dg=torch.autograd.grad(pred.sum(),region,allow_unused=True)[0]
    dscore=d(w["context"],w["actual"],w["labels"],region).sum()
    # With conditioning off and frozen critic parameters there is deliberately
    # no autograd graph. allow_unused alone does not permit graphless outputs.
    dd=torch.autograd.grad(dscore,region,allow_unused=True)[0] if dscore.requires_grad else None
    normg=0. if dg is None else float(dg.abs().sum())
    normd=0. if dd is None else float(dd.abs().sum())
    assert (normg>0 and normd>0) if active else (normg==0 and normd==0)
    return err,normg,normd

def main():
    assert js(OUT/"completion.json")["completed"]
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    data=load_frames(ROOT/"data/multicity_training_prefix_20261018")
    real=data["长沙"].copy()
    # Reconstruct without calling experimental frames/engineer.
    real["RH"]=np.minimum(np.maximum(real.RH,0),100)
    real["WS"]=np.sqrt(real.U10**2+real.V10**2)
    real["DI"]=real.BLH*real.WS;real["RI_proxy"]=real.NO2+real.MDA8
    for name,city in zip(NEIGH,["湘潭","株洲"]):
        assert data[city].Date.tolist()==real.Date.tolist()
        real[name]=data[city].PM25.clip(lower=0)
    assert daily_dates(real.Date).max()==np.datetime64("2021-02-21")
    checks=[];grads=[];maxgen=0.;maxgrad=0.;count=0;masserr=0.
    for fold,end,start,stop in FOLDS:
        train=real[real.Date<=end].reset_index(drop=True)
        fd=OUT/f"fold_{fold}";b=np.load(fd/"training_bundle.npz")
        raw=b["raw"];previous=b["previous"];labels0=b["labels"];q=b["quotas"];K=len(q)
        np.testing.assert_allclose(raw,train[NAMES].to_numpy()[7:],atol=1e-10,rtol=1e-12)
        assert b["dates"].tolist()==train.Date.tolist()[7:]
        trainregion=train[NEIGH].to_numpy()[7:]
        expected=((trainregion-train[NEIGH].min().to_numpy())/np.ptp(train[NEIGH].to_numpy(),axis=0)).astype(np.float32)
        np.testing.assert_array_equal(expected,b["regional"])
        np.testing.assert_allclose(b["context"],np.stack([
            ((train[NAMES].to_numpy()[i-7:i,:18]-b["minimum"][:18])/b["span"][:18]).astype(np.float32)
            for i in range(7,len(train))]),rtol=1e-6,atol=1e-7)
        prior=np.bincount(labels0,minlength=K)
        ap=js(CORE/f"audit_fold_{fold}/AP.json")
        selected=js(CORE/f"audit_fold_{fold}/selection.json")["selected"]
        centers=csv(CORE/f"audit_fold_{fold}/centers.csv")
        indices=[NAMES.index(n) for n in selected]
        mi=np.array(ap["feature_minimum"]);span=np.array(ap["feature_span"])
        ec=(centers[selected].to_numpy()-mi)/span
        ec/=np.maximum(np.linalg.norm(ec,axis=1,keepdims=True),1e-8)
        base=trainregion.mean(1);r=raw[:,0]-base
        for seed in SEEDS:
            sd=fd/f"seed_{seed}";plan=np.load(sd/"fixed_generation_plan.npz")
            ids=plan["context_ids"].ravel();labels=np.repeat(plan["requested"],64)
            assert np.array_equal(labels0[ids],labels)
            for route in ["off","on"]:
                dest=sd/route;qa=js(dest/"qualification.json");a=np.load(dest/"all_candidates.npz")
                fake=a["raw"];picked=a["selected_flat"];count+=len(fake)
                sp=np.maximum(np.ptp(raw,axis=0),1e-8)
                support=((fake>=raw.min(0)-1e-6*sp)&(fake<=raw.max(0)+1e-6*sp)).all(1)
                dr=raw-previous;dr[:,0]=np.log1p(raw[:,0])-np.log1p(previous[:,0])
                df=fake-previous[ids];df[:,0]=np.log1p(np.maximum(fake[:,0],0))-np.log1p(previous[ids,0])
                ds=np.maximum(np.ptp(dr,axis=0),1e-8)
                hist=((df>=dr.min(0)-1e-6*ds)&(df<=dr.max(0)+1e-6*ds)).all(1)
                res=fake[:,0]-base[ids];tol=1e-6*max(np.ptp(r),1e-8)
                regional=(res>=r.min()-tol)&(res<=r.max()+tol)
                domain=(fake[:,[0,1,2,3,5,6,7,17]]>=0).all(1)&(fake[:,4]>=0)&(fake[:,4]<=100)&(fake[:,8]>=0)&(fake[:,8]<=1)
                env=(fake[:,indices]-mi)/span;env/=np.maximum(np.linalg.norm(env,axis=1,keepdims=True),1e-8)
                score=np.exp(-.5*((fake[:,0,None]-centers.PM25.to_numpy()[None,:])/ap["sigma_y"])**2)*(env@ec.T)
                match=score.argmax(1)==labels
                disagree=match!=a["pass_match"]
                margin=score[np.arange(len(fake)),labels]-score.max(1)
                assert np.all(np.abs(margin[disagree])<2e-6)
                for name,v in [("support",support),("history",hist),("regional_residual_support",regional),("domains",domain)]:
                    np.testing.assert_array_equal(v,a[f"pass_{name}"])
                good=np.isfinite(fake).all(1)&support&hist&regional&domain&a["pass_match"]
                np.testing.assert_array_equal(good,a["eligible"])
                grid=good.reshape(-1,64);has=grid.any(1)
                np.testing.assert_array_equal(picked,np.flatnonzero(has)*64+grid.argmax(1)[has])
                acc=csv(dest/"accepted.csv");parents=ids[picked]
                np.testing.assert_allclose(acc[NAMES].to_numpy(float),fake[picked],atol=1e-10,rtol=0)
                np.testing.assert_array_equal(acc.parent_index.to_numpy(int),parents+7)
                np.testing.assert_array_equal(acc[NEIGH].to_numpy(float),trainregion[parents])
                assert acc.context_endpoint.tolist()==b["dates"][parents].tolist()
                # Independently reconstruct every bank qualification.
                nc=np.bincount(labels[picked],minlength=K)
                qualified=False
                if len(picked):
                    vals=fake[picked];lab=labels[picked];w=prior[lab]/nc[lab];w/=w.sum()
                    mu=w@vals;std=np.maximum(raw.std(0),1e-8)
                    cov=lambda j:float(w@((vals[:,0]-mu[0])*(vals[:,j]-mu[j]))/(std[0]*std[j]))
                    meanerr=float(np.max(np.abs(mu-raw.mean(0))/std))
                    vr=sum(prior[c]/len(raw)*np.var(raw[labels0==c,0]) for c in range(K))
                    vf=sum(prior[c]/len(raw)*np.var(vals[lab==c,0]) for c in range(K) if nc[c])
                    ratio=float(np.sqrt(vf/max(vr,1e-12)))
                    truecov=np.mean((raw[:,0]-raw[:,0].mean())*(base-base.mean()))/(std[0]*max(base.std(),1e-8))
                    gcov=w@((vals[:,0]-mu[0])*(base[parents]-w@base[parents]))/(std[0]*max(base.std(),1e-8))
                    qualified=bool(np.array_equal(nc,q) and cov(19)<=.01 and cov(20)>=-.01
                        and meanerr<=.5 and .5<=ratio<=2 and np.all(vals[:,0]<=raw[:,0].max()+1e-5)
                        and abs(gcov-truecov)<=.2)
                    assert abs(gcov-qa["regional_covariance_generated"])<1e-10
                    # Derived physical quantities must be exactly their definitions.
                    np.testing.assert_allclose(vals[:,18],np.hypot(vals[:,9],vals[:,10]),rtol=2e-6,atol=1e-5)
                    np.testing.assert_allclose(vals[:,19],vals[:,3]*vals[:,18],rtol=2e-6,atol=1e-4)
                    np.testing.assert_allclose(vals[:,20],vals[:,1]+vals[:,2],rtol=2e-6,atol=1e-4)
                assert qualified==qa["qualified"]
                cp=Path(qa["checkpoint"]);assert sha(cp)==qa["checkpoint_sha256"]
                if qa["reused"]:g,m=old.restore_generator(cp)
                else:
                    state=torch.load(cp,weights_only=False)
                    err,gg,dd=gradient_check(dest,state,route=="on");maxgrad=max(maxgrad,err)
                    grads.append(dict(fold=fold,seed=seed,route=route,gradient_error=err,regional_G_derivative_L1=gg,regional_D_derivative_L1=dd))
                    g,m=gan.restore_generator(cp)
                for s in range(0,len(picked),512):
                    pi=picked[s:s+512];ix=ids[pi]
                    with torch.no_grad():
                        _,v=m(g(torch.tensor(b["context"][ix]),torch.tensor(plan["noise"].reshape(-1,8)[pi]),
                            torch.tensor(labels[pi]),torch.tensor(b["regional"][ix])))
                    err=float(np.max(np.abs(v.numpy()-fake[pi])/b["span"]));maxgen=max(maxgen,err)
                    assert err<2e-6
                checks.append(dict(fold=fold,seed=seed,route=route,candidates=len(fake),accepted=len(picked),qualified=qualified))
    ledger=csv(OUT/"fit_ledger.csv");pred=csv(OUT/"predictions.csv");refs=csv(OUT/"reference.csv")
    maxpred=0.
    for row in ledger.itertuples(index=False):
        _,end,start,stop=next(t for t in FOLDS if t[0]==row.fold)
        val=real[real.Date.between(start,stop)].copy()
        np.testing.assert_array_equal(refs[refs.fold==row.fold].reference_pm25,val.PM25)
        m=joblib.load(row.path);assert sha(row.path)==row.model_sha256
        cols=ENV if row.arm=="E20_reference" else ENV+NEIGH
        with threadpool_limits(limits=2):
            p=m.predict(val[cols])
            hidden=val.copy();hidden.PM25=np.nan
            np.testing.assert_array_equal(p,m.predict(hidden[cols]))
        if row.residual_decoder:p+=val[NEIGH].mean(axis=1).to_numpy()
        if row.arm!="E20_reference":p=np.maximum(p,0.)
        saved=pred[(pred.fold==row.fold)&(pred.seed==row.seed)&(pred.arm==row.arm)].set_index("date").loc[val.Date].predicted_pm25.to_numpy()
        err=float(np.max(abs(saved-p)));maxpred=max(maxpred,err);assert err<1e-9
        if row.added_rows:
            w=np.load(OUT/f"fold_{row.fold}/seed_{row.seed}/{row.arm}_weights.npz")
            n=(real.Date<=end).sum();ids=w["parent_ids"];weights=w["weights"]
            mass=weights[:n]+np.bincount(ids,weights=weights[n:],minlength=n)
            masserr=max(masserr,float(np.max(abs(mass-1))));assert np.max(abs(mass-1))<1e-12
        if row.reason=="failed bank, fallback":assert not row.new_fit and row.added_rows==0
    for path,h in js(OUT/"protected_sources.json").items():assert sha(path)==h
    pd.DataFrame(checks).to_csv(OUT/"independent_bank_checks.csv",index=False)
    pd.DataFrame(grads).to_csv(OUT/"independent_gradient_checks.csv",index=False)
    result=dict(passed=True,new_GAN_gradient_replays=len(grads),candidate_rows_checked=count,
        predictor_replays=len(ledger),max_gradient_error=maxgrad,max_generated_scaled_error=maxgen,
        max_prediction_error=maxpred,max_parent_mass_error=masserr,source_hashes_unchanged=True,
        input_current_target_hidden=True,current_neighbour_condition_verified=True,numeric_cap="2021-02-21",
        no_new_training=True,no_outer_test=True)
    dump(OUT/"independent_verification.json",result);print(json.dumps(result,indent=2))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
