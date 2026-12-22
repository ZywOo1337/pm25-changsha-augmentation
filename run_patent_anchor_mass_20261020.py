"""Second-stage fixed-bank experiment preserving each real endpoint's mass."""
import sys,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import run_experiment as ex
from pm25_pipeline_v2 import load_frames
from full_environment_gan import FULL_NAMES,PREDICTORS
from evaluate_pm25_predictions_v2 import evaluate
from run_patent_lipschitz_repair_20261020 import ROOT,OUT,PREV,SEEDS,ROUTES,sha

def anchor_weights(n,ids):
    ids=np.asarray(ids)
    if not np.issubdtype(ids.dtype,np.integer) or (ids<0).any() or (ids>=n).any():
        raise ValueError("Explicit valid real endpoint indices required")
    copies=np.bincount(ids,minlength=n)
    real=1/(1+copies)
    synthetic=real[ids]
    mass=real+np.bincount(ids,weights=synthetic,minlength=n)
    np.testing.assert_allclose(mass,np.ones(n),rtol=0,atol=1e-14)
    return np.concatenate([real,synthetic]),copies

def main():
    out=OUT/"anchor_mass";out.mkdir(exist_ok=False)
    ex.dump_json(out/"protocol_before_fit.json",dict(
        stage="Exploratory after examining equal-weight pilot. No new GAN fits or changed bank qualification.",
        hypothesis="Duplicating rare training endpoints changes empirical objective mass. Preserve each parent total mass and test content beyond matching bootstrap.",
        rule="For parent i with k_i admitted derivatives, each real/derivative row receives 1/(1+k_i). Each parent total remains exactly1.",
        no_target_based_inference_gate=True,quality_failure="same frozen real-only fallback",
        comparison="Same candidate rows, HGB configuration, full20 inputs; only training sample weights differ.",
        note="This preserves objective weights, not tree split/min_samples_leaf/binning invariance. Matched real duplicates explicitly control those implementation effects.",
        patent_extension="Inverse quota synthesis unchanged. Effective downstream class mass preserved rather than rebalanced.",
        methods="General training-mass correction; not claimed as a new GAN algorithm.",
        seeds=SEEDS,routes=ROUTES,train_end="2018-02-21",evaluation_start="2018-03-01",evaluation_end="2019-02-28",
        numeric_cap="2021-02-21",validation_already_reused=True,
        adoption="All three seeds must qualify and no RMSE/all/ordinary or missed/false regression, high RMSE reduction at least5%, also beat paired weighted duplicates."))
    # Exact duplicate loss must be invariant for arbitrary fixed predictions.
    testids=np.array([0,0,0,2,2],int);w,_=anchor_weights(4,testids)
    testloss=np.array([1.,7.,3.,12.])
    assert abs(w@np.r_[testloss,testloss[testids]]-testloss.sum())<1e-12
    ex.dump_json(out/"mass_unit_check.json",dict(per_parent_mass_one=True,fixed_prediction_duplicate_loss_invariant=True))
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    f=ex.engineer(cs[cs.Date<="2018-02-21"].copy()).reset_index(drop=True)
    val=ex.engineer(cs[cs.Date.between("2018-03-01","2019-02-28")].copy())
    lookup={d:i for i,d in enumerate(f.Date)}
    cluster=pd.read_csv(PREV/"audit_fold_2018/training_labels.csv").label.to_numpy()
    original_count=np.bincount(cluster)
    predictions=[];ledger=[];mass_rows=[];fits=0;protected={}
    arms=["real_only"]+[r+"_"+k for r in ROUTES for k in ["GAN_mass","duplicate_mass"]]
    for seed in SEEDS:
        dest=out/f"seed_{seed}";dest.mkdir()
        basepath=PREV/f"feature_screen_ablation/seed_{seed}/real_only_HGB.joblib"
        for arm in arms:
            fitted=False;extra_n=0
            if arm=="real_only":
                path=basepath;reason="real-only"
            else:
                route,kind=arm.rsplit("_",2)[0],"_".join(arm.rsplit("_",2)[1:])
                bank=OUT/f"seed_{seed}/{route}"
                qp=bank/"qualification.json";protected[str(qp)]=sha(qp)
                qualified=json.loads(qp.read_text(encoding="utf-8"))["qualified"]
                if not qualified:
                    path=basepath;reason="unchanged quality rejection; zero extra rows"
                else:
                    filename="accepted.csv" if kind=="GAN_mass" else "matched_real.csv"
                    source=bank/filename;protected[str(source)]=sha(source)
                    extra=pd.read_csv(source,float_precision="round_trip");extra_n=len(extra)
                    ids=np.array([lookup[d] for d in extra.context_endpoint],int)
                    if not np.array_equal(cluster[ids],extra.requested_class):raise ValueError("Parent AP class mismatch")
                    weights,copies=anchor_weights(len(f),ids)
                    data=pd.concat([f,extra],ignore_index=True)
                    allclasses=np.r_[cluster,extra.requested_class.to_numpy()]
                    weighted_counts=np.bincount(allclasses,weights=weights,minlength=len(original_count))
                    np.testing.assert_allclose(weighted_counts,original_count,rtol=0,atol=1e-10)
                    pd.DataFrame(dict(parent_date=f.Date,copies=copies,real_weight=weights[:len(f)],
                        total_parent_mass=weights[:len(f)]+np.bincount(ids,weights=weights[len(f):],minlength=len(f))
                        )).to_csv(dest/f"{arm}_parent_weights.csv",index=False)
                    np.savez_compressed(dest/f"{arm}_weights.npz",weights=weights,parent_ids=ids)
                    for c in range(len(original_count)):
                        mass_rows.append(dict(seed=seed,arm=arm,cluster=c,original_count=int(original_count[c]),
                            equal_weight_augmented_count=int((allclasses==c).sum()),
                            corrected_effective_mass=float(weighted_counts[c])))
                    with threadpool_limits(limits=2):
                        model=ex.model_factory("hgb",seed,{})
                        model.fit(data[PREDICTORS],data.PM25,sample_weight=weights)
                    path=dest/f"{arm}_HGB.joblib";joblib.dump(model,path);fits+=1;fitted=True
                    reason="qualified fixed bank with exact parent-mass weights"
            if not fitted:model=joblib.load(path)
            with threadpool_limits(limits=2):p=model.predict(val[PREDICTORS])
            predictions.extend(dict(date=d,fold="2018",seed=seed,arm=arm,predicted_pm25=float(y)) for d,y in zip(val.Date,p))
            ledger.append(dict(seed=seed,arm=arm,new_fit=fitted,extra_rows=extra_n,model_path=str(path),reason=reason))
    pd.DataFrame(predictions).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(ledger).to_csv(out/"fit_ledger.csv",index=False)
    pd.DataFrame(mass_rows).to_csv(out/"class_mass_audit.csv",index=False)
    spec=dict(seeds=SEEDS,arms=arms,folds=[dict(fold="2018",start="2018-03-01",end="2019-02-28")],
        numeric_cap="2021-02-21",reference_kind="provided_final_table_unknown",day_window="unknown",threshold=75.)
    ex.dump_json(out/"evaluation_specification.json",spec)
    evaluate(out/"predictions.csv",PREV/"reference.csv",out/"evaluation",spec)
    assert all(sha(p)==h for p,h in protected.items())
    ex.dump_json(out/"completion.json",dict(completed=True,new_HGB_fits=fits,new_GAN_fits=0,banks_unchanged=protected))
    print(pd.read_csv(out/"evaluation/mean_seed_metrics.csv").to_string(index=False))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
