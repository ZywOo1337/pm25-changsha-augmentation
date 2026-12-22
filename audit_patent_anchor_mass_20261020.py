"""Verify per-parent/per-class objective mass and all weighted-model outputs."""
import sys,json
import run_experiment as ex
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from full_environment_gan import FULL_NAMES,PREDICTORS
from pm25_pipeline_v2 import load_frames
from run_patent_lipschitz_repair_20261020 import ROOT,OUT,PREV,sha

def main():
    folder=OUT/"anchor_mass"
    completion=json.loads((folder/"completion.json").read_text(encoding="utf-8"))
    assert all(sha(p)==h for p,h in completion["banks_unchanged"].items())
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    f=ex.engineer(cs[cs.Date<="2018-02-21"]).reset_index(drop=True)
    val=ex.engineer(cs[cs.Date.between("2018-03-01","2019-02-28")]).reset_index(drop=True)
    cls=pd.read_csv(PREV/"audit_fold_2018/training_labels.csv").label.to_numpy()
    ledger=pd.read_csv(folder/"fit_ledger.csv")
    pred=pd.read_csv(folder/"predictions.csv",float_precision="round_trip")
    metrics=pd.read_csv(folder/"evaluation/fold_metrics.csv")
    maxerr=0.;masserr=0.;scoreerr=0.;verified=[]
    for r in ledger.itertuples(index=False):
        if r.new_fit:
            route,kind=r.arm.rsplit("_",2)[0],"_".join(r.arm.rsplit("_",2)[1:])
            bank=OUT/f"seed_{r.seed}/{route}"
            q=json.loads((bank/"qualification.json").read_text(encoding="utf-8"))
            assert q["qualified"]
            p=bank/("accepted.csv" if kind=="GAN_mass" else "matched_real.csv")
            extra=pd.read_csv(p,float_precision="round_trip")
            ids=pd.Index(f.Date).get_indexer(extra.context_endpoint)
            assert (ids>=0).all()
            multiplicity=np.zeros(len(f),int)
            for i in ids:multiplicity[i]+=1
            expected=np.r_[1./(multiplicity+1),1./(multiplicity[ids]+1)]
            saved=np.load(folder/f"seed_{r.seed}/{r.arm}_weights.npz")
            np.testing.assert_array_equal(expected,saved["weights"])
            np.testing.assert_array_equal(ids,saved["parent_ids"])
            total=expected[:len(f)].copy()
            for i,weight in zip(ids,expected[len(f):]):total[i]+=weight
            err=float(np.max(abs(total-1)));masserr=max(masserr,err);assert err<1e-14
            mass=np.bincount(np.r_[cls,cls[ids]],weights=expected,minlength=cls.max()+1)
            np.testing.assert_allclose(mass,np.bincount(cls),atol=1e-10,rtol=0)
            verified.append(dict(seed=r.seed,arm=r.arm,total_weight=float(expected.sum()),
                real_rows=len(f),extra_rows=len(extra),max_parent_mass_error=err))
        elif r.arm!="real_only":assert r.extra_rows==0
        with threadpool_limits(limits=2):
            model=joblib.load(r.model_path);p=model.predict(val[PREDICTORS])
            hide=val.copy();hide.PM25=np.nan
            assert np.array_equal(p,model.predict(hide[PREDICTORS]))
        expected=pred[(pred.seed==r.seed)&(pred.arm==r.arm)].set_index("date").loc[val.Date,"predicted_pm25"].to_numpy()
        err=float(np.max(abs(p-expected)));maxerr=max(maxerr,err);assert err<1e-9
        m=metrics[(metrics.seed==r.seed)&(metrics.arm==r.arm)].iloc[0]
        err=p-val.PM25.to_numpy()
        for key,mask in [("rmse_all",np.ones(len(val),bool)),("rmse_high",val.PM25>75),("rmse_clean",val.PM25<=75)]:
            e=abs(float(np.sqrt(np.mean(err[mask]**2)))-m[key]);scoreerr=max(scoreerr,e);assert e<1e-9
    pd.DataFrame(verified).to_csv(folder/"independent_mass_checks.csv",index=False)
    result=dict(passed=True,new_weighted_models=int(ledger.new_fit.sum()),predictor_replays=len(ledger),
        max_parent_mass_error=masserr,max_prediction_error=maxerr,max_metric_error=scoreerr,
        generated_banks_unchanged=True,no_hidden_target_input=True,numeric_cap="2021-02-21",
        important_limit="Fixed-prediction empirical objective mass is preserved. HGB duplicate-row splitting/binning can still change; matched duplicate controls retained.")
    ex.dump_json(folder/"independent_verification.json",result)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
