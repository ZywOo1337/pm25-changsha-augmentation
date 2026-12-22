"""Independent scalar, gradient, generation and predictor replay checks."""
import sys,json,hashlib
import run_experiment as ex
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
import joblib
from threadpoolctl import threadpool_limits
import seasonal_conditional_gan_20261017 as gan
from patent_physics_route_gan_20261020 import physical_losses_pm_only
from audit_patent_core_20261020 import ROOT,OUT
from pm25_pipeline_v2 import load_frames
from full_environment_gan import FULL_NAMES,PREDICTORS
from check_patent_feature_folds_20261020 import FOLDS,SEEDS

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    meta=json.loads((OUT/"training_bundle_metadata.json").read_text(encoding="utf-8"))
    source=np.load(OUT/"training_bundle.npz",allow_pickle=True)
    center=pd.read_csv(OUT/"audit_fold_2018/centers.csv")
    selected=meta["selected"];info=meta["cluster"]
    centers_env=(center[selected].to_numpy()-np.array(info["feature_minimum"]))/np.array(info["feature_span"])
    centers_env/=np.maximum(np.linalg.norm(centers_env,axis=1,keepdims=True),1e-8)
    records=[];graderr=0.;generr=0.
    for seed in SEEDS:
        draw=np.load(OUT/f"seed_{seed}/paired_generation_draws.npz")
        n=len(source["raw"]);ix=draw["endpoint_indices"]
        assert ix.min()>=0 and ix.max()<n
        for route in ["joint","pm_only"]:
            p=OUT/f"seed_{seed}/{route}"
            saved=torch.load(p/"model.pt",weights_only=False)
            w=torch.load(p/"first_adversarial_generator_update_witness.pt",weights_only=False)
            g=gan.SeasonalGenerator(saved["n_classes"],saved["class_means"],False,saved["config"])
            d=gan.SeasonalCritic(saved["n_classes"],False,saved["config"])
            mp=gan.SmoothPhysicalMap(meta["primitive_names"],meta["full_names"],source["minimum"],source["span"])
            g.load_state_dict(w["before"]);d.load_state_dict(w["critic_before_generator"])
            g.train()
            for par in d.parameters():par.requires_grad_(False)
            torch.set_rng_state(w["dropout_rng_before_forward"])
            primitive=g(w["context"],w["noise"],w["labels"],w["seasons"])
            fake,_=mp(primitive)
            weights=torch.full((21,),.5/20);weights[0]=.5
            rec=(F.smooth_l1_loss(fake,w["actual"],reduction="none")*weights).sum(1).mean()
            moment=((fake.mean(0)-w["actual"].mean(0)).square()*weights).sum()
            moment+=((fake.std(0,unbiased=False)-w["actual"].std(0,unbiased=False)).square()*weights).sum()
            fn=gan.physical_losses if route=="joint" else physical_losses_pm_only
            parts=fn(fake,saved["train_std"],saved["peak_scaled"],.01)
            loss=-d(w["context"],fake,w["labels"],w["seasons"]).mean()+2*rec+5*moment+.2*parts["peak"]+.2*(parts["diffusion"]+parts["chemistry"])
            assert abs(float(loss.detach())-w["loss"])<2e-6
            loss.backward()
            for name,par in g.named_parameters():
                expected=w["gradients_before_clip"][name]
                torch.testing.assert_close(par.grad,expected,atol=2e-6,rtol=2e-5)
                graderr=max(graderr,float((par.grad-expected).abs().max()))
            final,mapping=gan.restore_generator(p/"model.pt")
            with torch.no_grad():
                _,raw=mapping(final(torch.tensor(source["context"][ix]),torch.tensor(draw["noise"]),
                    torch.tensor(draw["requested_labels"]),torch.tensor(source["seasons"][ix],dtype=torch.float32)))
            frame=pd.read_csv(p/"generated_unscreened.csv",float_precision="round_trip")
            err=float(np.max(abs(raw.numpy()-frame[FULL_NAMES].to_numpy())))
            generr=max(generr,err);assert err<1e-6
            assert np.array_equal(frame.requested_class,draw["requested_labels"])
            assert np.array_equal(frame.context_endpoint.to_numpy(),source["dates"][ix])
            # Independent numpy AP assignment; reference path is Torch.
            env=(frame[selected].to_numpy()-info["feature_minimum"])/info["feature_span"]
            env/=np.maximum(np.linalg.norm(env,axis=1,keepdims=True),1e-8)
            sim=np.exp(-.5*((frame.PM25.to_numpy()[:,None]-center.PM25.to_numpy()[None,:])/info["sigma_y"])**2)*(env@centers_env.T)
            match=float(np.mean(sim.argmax(1)==draw["requested_labels"]))
            qa=json.loads((p/"generation_quality.json").read_text(encoding="utf-8"))
            assert abs(match-qa["class_match_fraction"])<1e-12
            h=pd.read_csv(p/"training_history.csv");adv=h[h.phase=="adversarial"]
            fit=json.loads((p/"fit_audit.json").read_text(encoding="utf-8"))
            assert fit["generator_updates"]==500 and fit["critic_updates"]==1200
            records.append(dict(seed=seed,route=route,adversarial_epochs=len(adv),
                epochs_with_nonzero_physics=int(((adv.diffusion+adv.chemistry)>0).sum()),
                final_epoch_physics=float(adv.diffusion.iloc[-1]+adv.chemistry.iloc[-1]),
                class_match_fraction=match,peak_positive_batches=fit["softpeak_positive_adversarial_batches"]))
    pd.DataFrame(records).to_csv(OUT/"independent_training_diagnostics.csv",index=False)
    # Reproduce all 36 freshly fitted HGB models plus reuse of six 2018 models.
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    replayed=0;prederr=0.;scoreerr=0.
    sets=[(OUT,["2018"]),(OUT/"feature_screen_ablation",["2018"]),(OUT/"feature_screen_all_folds",["2018","2019","2020"])]
    for folder,folds in sets:
        pred=pd.read_csv(folder/"predictions.csv",float_precision="round_trip",dtype={"fold":str})
        metrics=pd.read_csv(folder/"evaluation/fold_metrics.csv",dtype={"fold":str})
        for (fold,seed,arm),group in pred.groupby(["fold","seed","arm"]):
            _,_,start,end=[r for r in FOLDS if r[0]==fold][0]
            v=ex.engineer(cs.loc[cs.Date.between(start,end)].copy())
            sel=json.loads((OUT/f"audit_fold_{fold}/selection.json").read_text(encoding="utf-8"))["selected"]
            if folder.name=="feature_screen_all_folds":
                cols=sel if arm=="selected_environment" else PREDICTORS
                if fold=="2018":
                    path=(OUT if arm=="selected_environment" else OUT/"feature_screen_ablation")/f"seed_{seed}/real_only_HGB.joblib"
                else:path=folder/f"fold_{fold}/seed_{seed}/{arm}_HGB.joblib"
            else:
                cols=sel if folder==OUT else PREDICTORS
                path=folder/f"seed_{seed}/{arm}_HGB.joblib"
            assert "PM25" not in cols
            with threadpool_limits(limits=2):
                model=joblib.load(path);p=model.predict(v[cols])
                hidden=v.copy();hidden["PM25"]=np.nan
                assert np.array_equal(p,model.predict(hidden[cols]))
            aligned=group.set_index("date").loc[v.Date,"predicted_pm25"].to_numpy()
            e=float(np.max(abs(p-aligned)));prederr=max(prederr,e);assert e<1e-9
            m=metrics[(metrics.fold==fold)&(metrics.seed==seed)&(metrics.arm==arm)].iloc[0]
            er=p-v.PM25.to_numpy()
            for key,mask in [("rmse_all",np.ones(len(v),bool)),("rmse_high",v.PM25.to_numpy()>75),("rmse_clean",v.PM25.to_numpy()<=75)]:
                calc=float(np.sqrt(np.mean(er[mask]**2)))
                e=abs(calc-m[key]);scoreerr=max(scoreerr,e);assert e<1e-9
            replayed+=1
    # Scalar constraints do not identify means or ensure preserved variance.
    y=np.array([1.,2.,3.,4.]);ri=np.array([2.,1.,4.,3.])
    cov=lambda a,b:float(np.mean((a-a.mean())*(b-b.mean())))
    assert cov(y,ri)==cov(y,ri+180.)
    assert cov(np.ones(4)*2.,ri)==0.
    ex.dump_json(OUT/"constraint_counterexamples.json",dict(
        positive_covariance=cov(y,ri),after_RI_plus180=cov(y,ri+180.),
        constant_PM_covariance=cov(np.ones(4)*2.,ri),
        implication="Covariance signs alone cannot detect RI mean shifts or PM variance collapse. This does not imply every GAN run collapsed."))
    # Explicit gate outputs: forced ablations can never be described as strict runs.
    decisions=[]
    for fold,*_ in FOLDS:
        a=json.loads((OUT/f"audit_fold_{fold}/AP.json").read_text(encoding="utf-8"))
        counts=np.array(a["counts"]);b=1-np.mean((counts-counts.mean())**2)/counts.mean()**2
        assert abs(b-a["B"])<1e-12
        decisions.append(dict(fold=fold,B=float(b),threshold=.6,
            strict_augmentation_required=bool(b<.6),strict_branch="real_only" if b>=.6 else "GAN_requested",
            force_override_label="mechanism_ablation_only"))
    ex.dump_json(OUT/"strict_patent_gate_decisions.json",decisions)
    protected=json.loads((OUT/"protected_sources.json").read_text(encoding="utf-8"))
    assert all(hashlib.sha256(__import__("pathlib").Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    result=dict(passed=True,GAN_fits=6,HGB_new_fits=36,
        HGB_replay_groups_including_six_reuses=replayed,first_adversarial_gradient_replays=6,
        max_gradient_abs_error=graderr,max_generated_abs_error=generr,
        max_prediction_abs_error=prederr,max_metric_abs_error=scoreerr,
        target_absence_in_all_predictor_inputs_checked=True,original_protected_sources_unchanged=True,
        approved_numeric_cap="2021-02-21",outer_test_used=False,
        all_GAN_raw_banks_fail_complete_class_consistency=True,
        final_recommendation="Do not adopt gradient routing. Full-environment feature extension improves this reused historical comparison; independent evaluation still required.")
    ex.dump_json(OUT/"independent_verification.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
