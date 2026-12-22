"""Check screening on all three historical folds; reuse finished 2018 fits."""
import sys,json
import run_experiment as ex
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from pm25_pipeline_v2 import load_frames
from evaluate_pm25_predictions_v2 import evaluate
from full_environment_gan import PREDICTORS
from audit_patent_core_20261020 import ROOT,OUT

FOLDS=[("2018","2018-02-21","2018-03-01","2019-02-28"),
       ("2019","2019-02-21","2019-03-01","2020-02-29"),
       ("2020","2020-02-22","2020-03-01","2021-02-21")]
SEEDS=[42,2026,3407]

def main():
    out=OUT/"feature_screen_all_folds";out.mkdir(exist_ok=False)
    ex.dump_json(out/"protocol_before_fit.json",dict(
        hypothesis="Check the direction of selected versus full-environment feature ablation across all permitted historical folds.",
        selection_stage="Exploratory after seeing 2018 full-feature improvement; all folds have been used previously.",
        new_GAN_fits=0,new_HGB_fits=12,reused_2018_HGB_fits=6,
        folds=FOLDS,seeds=SEEDS,arms=["selected_environment","full_environment"],
        same_fixed_HGB=True,same_real_rows=True,synthetic_rows=0,
        unchanged_AP_clustering_and_DI_RI=True,numeric_cap="2021-02-21",
        no_winner_or_independent_generalization_claim=True))
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    pred=[];ref=[]
    for fold,end,start,stop in FOLDS:
        tr=ex.engineer(cs.loc[cs.Date<=end].copy());val=ex.engineer(cs.loc[cs.Date.between(start,stop)].copy())
        selected=json.loads((OUT/f"audit_fold_{fold}/selection.json").read_text(encoding="utf-8"))["selected"]
        ref.extend(dict(date=d,fold=fold,reference_pm25=float(y)) for d,y in zip(val.Date,val.PM25))
        for seed in SEEDS:
            folder=out/f"fold_{fold}/seed_{seed}";folder.mkdir(parents=True)
            for arm,cols in [("selected_environment",selected),("full_environment",PREDICTORS)]:
                with threadpool_limits(limits=2):
                    if fold=="2018":
                        p=(OUT/f"seed_{seed}/real_only_HGB.joblib" if arm=="selected_environment" else
                           OUT/f"feature_screen_ablation/seed_{seed}/real_only_HGB.joblib")
                        m=joblib.load(p)
                    else:
                        m=ex.model_factory("hgb",seed,{})
                        m.fit(tr[cols],tr.PM25)
                        joblib.dump(m,folder/f"{arm}_HGB.joblib")
                    y=m.predict(val[cols])
                pred.extend(dict(date=d,fold=fold,seed=seed,arm=arm,predicted_pm25=float(p)) for d,p in zip(val.Date,y))
    pd.DataFrame(pred).to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(ref).to_csv(out/"reference.csv",index=False)
    spec=dict(seeds=SEEDS,arms=["selected_environment","full_environment"],
        folds=[dict(fold=f,start=s,end=e) for f,_,s,e in FOLDS],numeric_cap="2021-02-21",
        reference_kind="provided_final_table_unknown",day_window="unknown",threshold=75.)
    ex.dump_json(out/"evaluation_specification.json",spec)
    evaluate(out/"predictions.csv",out/"reference.csv",out/"evaluation",spec)
    ex.dump_json(out/"completion.json",dict(completed=True,new_HGB_fits=12,new_GAN_fits=0,reused_2018_HGB_fits=6))
    print(pd.read_csv(out/"evaluation/mean_seed_metrics.csv").to_string(index=False))
    m=pd.read_csv(out/"evaluation/fold_metrics.csv")
    print(m.groupby(["fold","arm"])[["rmse_all","rmse_high","rmse_clean","n_missed_events","n_false_predicted_events"]].mean().to_string())

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8");main()
