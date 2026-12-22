"""Frozen earliest-fold pilot of joint versus PM-only physics gradients."""
from pathlib import Path
import sys, json, hashlib, time
import run_experiment as ex
import numpy as np
import pandas as pd
import torch
import joblib
from threadpoolctl import threadpool_limits
from pm25_pipeline_v2 import load_frames, daily_dates
from evaluate_pm25_predictions_v2 import evaluate
from full_environment_gan import PRIMITIVES, FULL_NAMES
from class_consistency_losses import APClassConsistency
from physics import exact_quotas
import seasonal_conditional_gan_20261017 as gan
from patent_physics_route_gan_20261020 import train, self_test
from audit_patent_core_20261020 import ROOT, OUT

SEEDS=[42,2026,3407]
ARMS=["real_only","quota_resample","GAN_joint","GAN_pm_only"]

def write_json(p,v):
    ex.dump_json(p,v)

def prepare():
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    if np.any(np.diff(daily_dates(cs.Date))!=np.timedelta64(1,"D")):
        raise ValueError("Continuous daily chronology required")
    f=ex.engineer(cs.loc[cs.Date<="2018-02-21"].reset_index(drop=True))
    # Strict checks: no silent replacement of target or clipping of inputs.
    if not np.isfinite(f[FULL_NAMES]).all().all():raise ValueError("Nonfinite real row")
    if (f[["PM25","MDA8","NO2","BLH","SLP","SSR","T2m","TP"]]<0).any().any():
        raise ValueError("Invalid input must be handled by a separate protocol")
    if not f.RH.between(0,100).all() or not f.TCC.between(0,1).all():
        raise ValueError("Invalid bounded input")
    audit=OUT/"audit_fold_2018"
    labels=pd.read_csv(audit/"training_labels.csv")
    assert labels.date.tolist()==f.Date.tolist()
    selected=json.loads((audit/"selection.json").read_text(encoding="utf-8"))["selected"]
    cluster=json.loads((audit/"AP.json").read_text(encoding="utf-8"))
    centers=pd.read_csv(audit/"centers.csv")
    raw=f[FULL_NAMES].to_numpy(float)
    minimum=raw.min(0);span=np.maximum(np.ptp(raw,axis=0),1e-8)
    scaled=((raw-minimum)/span).astype(np.float32)
    lab=labels.label.to_numpy(int)[7:]
    nclass=len(cluster["counts"])
    means=np.stack([scaled[7:,:18][lab==c].mean(0) for c in range(nclass)])
    months=pd.to_datetime(f.Date.iloc[7:]).dt.month.to_numpy()
    cold=np.isin(months,[11,12,1,2,3]).astype(float)
    bundle=dict(context=np.stack([scaled[i-7:i,:18] for i in range(7,len(f))]),
                real=scaled[7:],labels=lab,seasons=np.column_stack([cold,1-cold]),
                minimum=minimum,span=span,maximum=float(f.PM25.max()),class_means=means,
                primitive_names=PRIMITIVES,full_names=FULL_NAMES,
                metadata=dict(train_start=f.Date.iloc[0],train_end=f.Date.iloc[-1],
                              numeric_cap="2021-02-21",reference_kind="provided_final_table_unknown",
                              physical_policy="reject_invalid",selected=selected,season_on=False))
    q=exact_quotas(cluster["counts"],int(np.floor(.3*len(f))))
    return f,selected,cluster,centers,bundle,q

def quality(raw, requested, actual, labels, ap, q, minimum, span):
    # Prior-standardized means diagnose a change beyond the planned quota mix.
    nclass=len(q);n=np.bincount(labels,minlength=nclass)
    w=np.array([n[c]/q[c] for c in requested],float);w/=w.sum()
    target_mean=actual.mean(0);target_std=np.maximum(actual.std(0),1e-8)
    fake_natural_mean=w@raw
    scores=ap.similarity(torch.tensor(raw,dtype=torch.float32)).detach().numpy()
    assigned=scores.argmax(1)
    scaled=(raw-minimum)/span
    std=np.maximum(((actual-minimum)/span).std(0),1e-5)
    def cov(x,y,weights):
        return float(weights@((x-weights@x)*(y-weights@y)))
    stats=dict(n_generated=len(raw),requested_counts=np.bincount(requested,minlength=nclass).tolist(),
        assigned_counts=np.bincount(assigned,minlength=nclass).tolist(),
        class_match_fraction=float(np.mean(assigned==requested)),
        peak_exceed_count=int((raw[:,0]>actual[:,0].max()+1e-5).sum()),
        high_fraction=float(np.mean(raw[:,0]>75)),
        natural_mean_PM_error=float(fake_natural_mean[0]-target_mean[0]),
        natural_mean_RI_error=float(fake_natural_mean[20]-target_mean[20]),
        environment_mean_abs_standardized_error=float(np.abs((fake_natural_mean-target_mean)/target_std)[1:].mean()),
        natural_cov_DI_scaled=cov(scaled[:,0],scaled[:,19],w)/(std[0]*std[19]),
        natural_cov_RI_scaled=cov(scaled[:,0],scaled[:,20],w)/(std[0]*std[20]))
    # This is a deliberately unscreened bank; failing it cannot be called a
    # quota/class/physics-qualified augmentation result.
    stats["quality_pass"]=bool(stats["class_match_fraction"]==1. and
        stats["peak_exceed_count"]==0 and stats["natural_cov_DI_scaled"]<=.01 and
        stats["natural_cov_RI_scaled"]>=-.01)
    return stats

def main():
    if (OUT/"pilot_protocol.json").exists():raise FileExistsError("Pilot already started")
    test=self_test()
    protocol=dict(task="same_day_Changsha_estimation",numeric_cap="2021-02-21",
        stage="earliest chronological historical fold mechanism pilot, not final model selection",
        train_start="2015-03-01",train_end="2018-02-21",
        unused_gap=["2018-02-22","2018-02-28"],
        evaluation_start="2018-03-01",evaluation_end="2019-02-28",
        seeds=SEEDS,arms=ARMS,new_GAN_fits=6,downstream="HGB fixed200 iterations on fold-selected same-day environment",
        augmentation_ratio=.3,synthetic_sample_weight=1.,
        quota="exact inverse all-training AP class counts, floor(.3*n_train) total",
        generator=gan.DEFAULT_CONFIG,
        hypothesis="Routing only covariance gradients to PM may reduce environmental distortion and improve augmented prediction.",
        modification="Environment output coordinates detached for DI/RI covariance terms only. Other loss gradients unchanged.",
        paired="Identical parameter initialization, training row order, noise/dropout, generation context/noise and resample indices",
        physics_reference="Natural empirical training minibatches; generated bank quality reweighted to natural class prior.",
        generated_bank="Unscreened fixed budget; requested class counts exact. Actual class drift and peak excess retained and flagged.",
        strict_patent="B<.6 is not triggered; strict branch is real_only. Augmented arms are explicitly forced mechanism ablations.",
        patent_extensions=["class embedding","critic64/64/32","WGAN-GP","reconstruction and moment losses","PM-only gradient routing"],
        shared_parameter_warning="Environmental outputs may still change through shared parameters; no guarantee of fixed environments.",
        adoption_gate=dict(all_seeds_required=True,quality_pass=True,rmse_all_not_worse_than_real_and_joint=True,
                           rmse_high_reduction_min_fraction=.05,rmse_clean_increase_max_fraction=.01,
                           missed_events_and_false_events_not_worse=True),
        source_limits="RI=NO2+MDA8 is an aggregation proxy, not verified chemical kinetics. Upstream CTGAN fit scope and labels unknown.",
        repeated_validation=True,checkpoint="last epoch only",target_replacement=False,
        final_C_spatial_baseline_not_comparable_due_to_different_input_information=True)
    write_json(OUT/"pilot_protocol.json",protocol)
    write_json(OUT/"gradient_route_unit_checks.json",test)
    f,selected,cluster,centers,bundle,q=prepare()
    assert not cluster["expansion_triggered"]
    ids=np.arange(7,len(f))
    raw=f[FULL_NAMES].to_numpy(float)[ids]
    ap=APClassConsistency(selected,centers,cluster)
    saved=OUT/"training_bundle.npz"
    np.savez_compressed(saved,**{k:bundle[k] for k in ["context","real","labels","seasons","minimum","span","class_means"]},
                        raw=raw,dates=f.Date.to_numpy()[ids],quotas=q)
    write_json(OUT/"training_bundle_metadata.json",dict(primitive_names=PRIMITIVES,full_names=FULL_NAMES,selected=selected,
        cluster=cluster,maximum=bundle["maximum"],metadata=bundle["metadata"]))
    fit_records=[];quality_records=[]
    for seed in SEEDS:
        rng=np.random.default_rng(seed+201020)
        requested=np.repeat(np.arange(len(q)),q)
        ix=np.concatenate([rng.choice(np.flatnonzero(bundle["labels"]==c),int(q[c]),replace=True) for c in range(len(q))])
        noise=rng.normal(size=(len(ix),gan.DEFAULT_CONFIG["noise_dim"])).astype(np.float32)
        seedout=OUT/f"seed_{seed}";seedout.mkdir()
        np.savez_compressed(seedout/"paired_generation_draws.npz",endpoint_indices=ix,requested_labels=requested,noise=noise)
        bank=pd.DataFrame(raw[ix],columns=FULL_NAMES)
        bank["requested_class"]=requested;bank["context_endpoint"]=f.Date.to_numpy()[ids[ix]]
        bank.to_csv(seedout/"quota_resample.csv",index=False)
        for route in ["joint","pm_only"]:
            path=seedout/route
            print(f"TRAIN seed={seed} route={route}",flush=True)
            result=train(bundle,seed,path,route)
            fit_records.append({**result,"route":route})
            g,mapping=gan.restore_generator(path/"model.pt")
            with torch.no_grad():
                primitive=g(torch.tensor(bundle["context"][ix]),torch.tensor(noise),
                    torch.tensor(requested),torch.tensor(bundle["seasons"][ix],dtype=torch.float32))
                _,generated=mapping(primitive)
            generated=generated.numpy().astype(float)
            if not np.isfinite(generated).all():raise FloatingPointError("Nonfinite generation")
            frame=pd.DataFrame(generated,columns=FULL_NAMES)
            frame["requested_class"]=requested;frame["context_endpoint"]=f.Date.to_numpy()[ids[ix]]
            frame.to_csv(path/"generated_unscreened.csv",index=False)
            qa=quality(generated,requested,raw,bundle["labels"],ap,q,bundle["minimum"],bundle["span"])
            write_json(path/"generation_quality.json",qa)
            quality_records.append(dict(seed=seed,route=route,**{k:v for k,v in qa.items() if not isinstance(v,list)}))
        # Tensor equality instead of file byte equality: checkpoint containers
        # include nonparameter metadata which differs by arm.
        a=torch.load(seedout/"joint/initial_state.pt",weights_only=False)
        b=torch.load(seedout/"pm_only/initial_state.pt",weights_only=False)
        assert all(torch.equal(a[k][v],b[k][v]) for k in ["generator","critic"] for v in a[k])
        with np.load(seedout/"joint/shared_plan.npz") as a,np.load(seedout/"pm_only/shared_plan.npz") as b:
            assert all(np.array_equal(a[k],b[k]) for k in a.files)
    pd.DataFrame(quality_records).to_csv(OUT/"generation_quality.csv",index=False)
    write_json(OUT/"all_GAN_fit_receipts.json",fit_records)
    # Evaluation labels are materialized only after all GAN training is complete.
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    evaluation=ex.engineer(cs.loc[cs.Date.between("2018-03-01","2019-02-28")].reset_index(drop=True))
    assert len(evaluation)==365
    preds=[]
    for seed in SEEDS:
        for arm in ARMS:
            base=f.copy()
            if arm!="real_only":
                p=(OUT/f"seed_{seed}/quota_resample.csv" if arm=="quota_resample" else
                   OUT/f"seed_{seed}/{arm.removeprefix('GAN_')}/generated_unscreened.csv")
                base=pd.concat([base,pd.read_csv(p)],ignore_index=True)
            with threadpool_limits(limits=2):
                model=ex.model_factory("hgb",seed,{})
                model.fit(base[selected],base.PM25)
                predicted=model.predict(evaluation[selected])
            joblib.dump(model,OUT/f"seed_{seed}/{arm}_HGB.joblib")
            preds.extend(dict(date=date,fold="2018",seed=seed,arm=arm,predicted_pm25=float(p))
                         for date,p in zip(evaluation.Date,predicted))
    pd.DataFrame(preds).to_csv(OUT/"predictions.csv",index=False)
    reference=pd.DataFrame(dict(date=evaluation.Date,fold="2018",reference_pm25=evaluation.PM25))
    reference.to_csv(OUT/"reference.csv",index=False)
    spec=dict(seeds=SEEDS,arms=ARMS,folds=[dict(fold="2018",start="2018-03-01",end="2019-02-28")],
              numeric_cap="2021-02-21",reference_kind="provided_final_table_unknown",day_window="unknown",threshold=75.)
    write_json(OUT/"evaluation_specification.json",spec)
    evaluate(OUT/"predictions.csv",OUT/"reference.csv",OUT/"evaluation",spec)
    protected=json.loads((OUT/"protected_sources.json").read_text(encoding="utf-8"))
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in protected.items())
    write_json(OUT/"pilot_completion.json",dict(completed=True,new_GAN_fits=6,new_HGB_fits=12,
               all_final_checkpoints=True,paired_initial_states_and_random_plans_equal=True,
               original_sources_unchanged=True,outer_test_access=False))
    print(pd.read_csv(OUT/"evaluation/mean_seed_metrics.csv").to_string(index=False),flush=True)
    print(pd.DataFrame(quality_records).to_string(index=False),flush=True)

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
