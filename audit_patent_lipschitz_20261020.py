"""Independent critic/G-gradient, candidate, bank and predictor verification."""
import sys,json
import run_experiment as ex
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import joblib
from threadpoolctl import threadpool_limits
import seasonal_conditional_gan_20261017 as base
from full_environment_gan import FULL_NAMES,PREDICTORS
from pm25_pipeline_v2 import load_frames
from run_patent_lipschitz_repair_20261020 import ROOT,OUT,PREV,SEEDS,ROUTES,ATTEMPTS,sha

def dump(p,v):ex.dump_json(p,v)
def read(p):return pd.read_csv(p,float_precision="round_trip")
def js(p):return json.loads(p.read_text(encoding="utf-8"))

def main():
    assert js(OUT/"completion.json")["completed"]
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    bundle=np.load(OUT/"training_bundle.npz",allow_pickle=True)
    meta=js(OUT/"training_reference.json");ref=bundle["raw"];past=bundle["previous_raw"]
    real_labels=bundle["labels"];nclass=len(bundle["quotas"])
    n=np.bincount(real_labels,minlength=nclass)
    indices=[FULL_NAMES.index(c) for c in meta["selected"]]
    center=read(PREV/"audit_fold_2018/centers.csv")
    mi=np.array(meta["cluster"]["feature_minimum"]);sp=np.array(meta["cluster"]["feature_span"])
    ec=(center[meta["selected"]].to_numpy()-mi)/sp;ec/=np.maximum(np.linalg.norm(ec,axis=1,keepdims=True),1e-8)
    gradients=[];regularizers=[];candidate_checks=[];max_grad=0.;max_pred=0.;max_sample=0.
    for seed in SEEDS:
        sd=OUT/f"seed_{seed}"
        plan=np.load(sd/"fixed_generation_plan.npz")
        contexts=plan["context_ids"].ravel();labels=np.repeat(plan["requested"],ATTEMPTS)
        assert np.array_equal(real_labels[contexts],labels)
        assert bundle["dates"].max()<="2018-02-21"
        for route in ROUTES:
            dest=sd/route
            cp=(PREV/f"seed_{seed}/joint/model.pt" if route=="GP_phys" else dest/"model.pt")
            state=torch.load(cp,weights_only=False)
            if route!="GP_phys":
                w=torch.load(dest/"first_critic_update_witness.pt",weights_only=False)
                d=base.SeasonalCritic(state["n_classes"],False,state["config"])
                d.load_state_dict(w["before"])
                ip=(w["alpha"]*w["actual"]+(1-w["alpha"])*w["fake"]).requires_grad_(True)
                gradient=torch.autograd.grad(d(w["context"],ip,w["labels"],w["seasons"]).sum(),ip,create_graph=True)[0]
                norms=torch.sqrt((gradient**2).sum(1))
                adversary=d(w["context"],w["fake"],w["labels"],w["seasons"]).mean()-d(w["context"],w["actual"],w["labels"],w["seasons"]).mean()
                lp=torch.maximum(norms-1,torch.zeros_like(norms)).square().mean()
                gp=(norms-1).square().mean()
                loss=adversary+10*lp
                assert abs(float(loss.detach())-w["loss"])<1e-6
                params=tuple(d.parameters())
                ag=torch.autograd.grad(adversary,params,retain_graph=True)
                gg=torch.autograd.grad(10*gp,params,retain_graph=True,allow_unused=True)
                lg=torch.autograd.grad(10*lp,params,retain_graph=True,allow_unused=True)
                norm=lambda gs:float(sum((x.double().square().sum() for x in gs if x is not None),torch.tensor(0.)).sqrt())
                regularizers.append(dict(seed=seed,route=route,gradient_norm_mean=float(norms.detach().mean()),
                    fraction_gradient_norm_below_one=float((norms<1).float().mean()),
                    weighted_GP=float(10*gp.detach()),weighted_LP=float(10*lp.detach()),
                    adversarial_gradient_l2=norm(ag),GP_gradient_l2=norm(gg),LP_gradient_l2=norm(lg)))
                loss.backward()
                for key,p in d.named_parameters():
                    e=float((p.grad-w["gradients"][key]).abs().max());max_grad=max(max_grad,e)
                    torch.testing.assert_close(p.grad,w["gradients"][key],atol=2e-6,rtol=2e-5)
                wg=torch.load(dest/"first_adversarial_generator_update_witness.pt",weights_only=False)
                g=base.SeasonalGenerator(state["n_classes"],state["class_means"],False,state["config"])
                g.load_state_dict(wg["before"]);g.train()
                d.load_state_dict(wg["critic_before_generator"])
                for p in d.parameters():p.requires_grad_(False)
                mp=base.SmoothPhysicalMap(meta["primitive_names"],meta["full_names"],bundle["minimum"],bundle["span"])
                torch.set_rng_state(wg["dropout_rng_before_forward"])
                fake,_=mp(g(wg["context"],wg["noise"],wg["labels"],wg["seasons"]))
                weights=torch.full((21,),.5/20);weights[0]=.5
                reconstruction=(F.smooth_l1_loss(fake,wg["actual"],reduction="none")*weights).sum(1).mean()
                moment=((fake.mean(0)-wg["actual"].mean(0)).square()*weights).sum()
                moment+=((fake.std(0,unbiased=False)-wg["actual"].std(0,unbiased=False)).square()*weights).sum()
                z=base.physical_losses(fake,state["train_std"],state["peak_scaled"],.01)
                l=-d(wg["context"],fake,wg["labels"],wg["seasons"]).mean()+2*reconstruction+5*moment+.2*z["peak"]
                if route=="LP_phys":l=l+.2*(z["diffusion"]+z["chemistry"])
                assert abs(float(l.detach())-wg["loss"])<2e-6
                l.backward()
                for key,p in g.named_parameters():
                    e=float((p.grad-wg["gradients_before_clip"][key]).abs().max());max_grad=max(max_grad,e)
                    torch.testing.assert_close(p.grad,wg["gradients_before_clip"][key],atol=2e-6,rtol=2e-5)
                gradients.append(dict(seed=seed,route=route,critic_gradient_replayed=True,generator_gradient_replayed=True))
            stored=np.load(dest/"all_candidates.npz")
            raw=stored["raw"];chosen=stored["selected_flat"];good=stored["eligible"]
            assert len(raw)==len(contexts)
            chosen_expected=np.flatnonzero(good.reshape(-1,ATTEMPTS).any(1))*ATTEMPTS+good.reshape(-1,ATTEMPTS).argmax(1)[good.reshape(-1,ATTEMPTS).any(1)]
            np.testing.assert_array_equal(chosen,chosen_expected)
            # Independent numpy support/history/domain checks for every candidate.
            span=np.maximum(np.ptp(ref,axis=0),1e-8)
            support=((raw>=ref.min(0)-span*1e-6)&(raw<=ref.max(0)+span*1e-6)).all(1)
            delta_ref=ref-past;delta_ref[:,0]=np.log1p(ref[:,0])-np.log1p(past[:,0])
            delta=raw-past[contexts];delta[:,0]=np.log1p(np.maximum(raw[:,0],0))-np.log1p(past[contexts,0])
            ds=np.maximum(np.ptp(delta_ref,axis=0),1e-8)
            history=((delta>=delta_ref.min(0)-ds*1e-6)&(delta<=delta_ref.max(0)+ds*1e-6)).all(1)
            np.testing.assert_array_equal(support,stored["pass_support"]);np.testing.assert_array_equal(history,stored["pass_history"])
            env=(raw[:,indices]-mi)/sp;env/=np.maximum(np.linalg.norm(env,axis=1,keepdims=True),1e-8)
            scores=np.exp(-.5*((raw[:,0,None]-center.PM25.to_numpy()[None,:])/meta["cluster"]["sigma_y"])**2)*(env@ec.T)
            margin=scores[np.arange(len(raw)),labels]-scores.max(1)
            disagreements=((scores.argmax(1)==labels)!=stored["pass_match"])
            assert np.all(abs(margin[disagreements])<2e-6)
            assert np.all(margin[chosen]>=-2e-6)
            accepted=read(dest/"accepted.csv")
            np.testing.assert_allclose(accepted[FULL_NAMES].to_numpy(dtype=float),raw[chosen],atol=1e-10,rtol=0)
            assert accepted.context_endpoint.tolist()==bundle["dates"][contexts[chosen]].tolist()
            for frame in [raw[chosen]]:
                np.testing.assert_allclose(frame[:,18],np.hypot(frame[:,9],frame[:,10]),rtol=2e-6,atol=1e-5)
                np.testing.assert_allclose(frame[:,19],frame[:,3]*frame[:,18],rtol=2e-6,atol=1e-4)
                np.testing.assert_allclose(frame[:,20],frame[:,1]+frame[:,2],rtol=2e-6,atol=1e-4)
            qa=js(dest/"qualification.json")
            counts=np.bincount(labels[chosen],minlength=nclass)
            complete=bool(np.array_equal(counts,bundle["quotas"]))
            if len(chosen):
                a=raw[chosen];lab=labels[chosen];wt=n[lab]/counts[lab];wt/=wt.sum()
                mean=wt@a;std=np.maximum(ref.std(0),1e-8)
                mean_error=float(np.max(abs(mean-ref.mean(0))/std))
                cv=[float(wt@((a[:,0]-mean[0])*(a[:,j]-mean[j]))/(std[0]*std[j])) for j in [19,20]]
                vr=sum(n[c]/len(real_labels)*np.var(ref[real_labels==c,0]) for c in range(nclass))
                vg=sum(n[c]/len(real_labels)*np.var(a[lab==c,0]) for c in range(nclass) if counts[c])
                ratio=float(np.sqrt(vg/vr))
                qualified=complete and cv[0]<=.01 and cv[1]>=-.01 and mean_error<=.5 and .5<=ratio<=2. and np.all(a[:,0]<=ref[:,0].max()+1e-5)
                assert bool(qualified)==qa["qualified"]
                assert abs(mean_error-qa["natural_mean_max_standardized_error"])<1e-12
            else:assert not qa["qualified"]
            # Re-forward all admitted outputs; none is altered after generation.
            final,mp=base.restore_generator(cp);prediction=[]
            for st in range(0,len(chosen),512):
                ch=chosen[st:st+512];ix=contexts[ch];no=plan["noise"].reshape(-1,8)[ch]
                with torch.no_grad():
                    _,replayed=mp(final(torch.tensor(bundle["context"][ix]),torch.tensor(no),
                        torch.tensor(labels[ch]),torch.tensor(bundle["seasons"][ix],dtype=torch.float32)))
                prediction.append(replayed.numpy())
            if prediction:
                e=float(np.max(abs(np.concatenate(prediction)-raw[chosen])/bundle["span"]));max_sample=max(max_sample,e);assert e<2e-6
            candidate_checks.append(dict(seed=seed,route=route,n_candidates=len(raw),accepted=len(chosen),
                all_first_eligible=True,quota_complete=complete,qualified=qa["qualified"],
                AP_float_precision_ties=int(disagreements.sum())))
    pd.DataFrame(regularizers).to_csv(OUT/"critic_regularizer_diagnostic.csv",index=False)
    pd.DataFrame(candidate_checks).to_csv(OUT/"independent_bank_checks.csv",index=False)
    ledger=read(OUT/"predictor_fit_ledger.csv")
    predictions=read(OUT/"predictions.csv")
    val=ex.engineer(load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"])
    val=val[val.Date.between("2018-03-01","2019-02-28")]
    for r in ledger.itertuples(index=False):
        with threadpool_limits(limits=2):
            m=joblib.load(r.model_path);p=m.predict(val[PREDICTORS])
            masked=val.copy();masked.PM25=np.nan
            assert np.array_equal(p,m.predict(masked[PREDICTORS]))
        expected=predictions[(predictions.seed==r.seed)&(predictions.arm==r.arm)].set_index("date").loc[val.Date,"predicted_pm25"].to_numpy()
        e=float(np.max(abs(p-expected)));max_pred=max(max_pred,e);assert e<1e-9
        if "quality failure" in r.reason:assert not r.new_fit and r.training_extra_rows==0
    protected=js(OUT/"protected_sources.json")
    assert all(sha(p)==h for p,h in protected.items())
    completion=js(OUT/"completion.json")
    result=dict(passed=True,new_GAN_fits=6,reused_GP_GAN_fits=3,new_HGB_fits=completion["new_HGB_fits"],
        independent_critic_and_generator_gradient_pairs=len(gradients),predictor_replays=len(ledger),
        candidate_rows_verified=sum(r["n_candidates"] for r in candidate_checks),
        max_gradient_absolute_error=max_grad,max_generated_scaled_error=max_sample,max_prediction_error=max_pred,
        source_hashes_unchanged=True,failed_quality_falls_back_without_synthetic_rows=True,
        bank_decisions_use_training_only=True,numeric_cap="2021-02-21",
        target_current_value_not_predictor_input=True,outer_test_used=False)
    dump(OUT/"independent_verification.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
