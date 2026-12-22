"""Exploratory second-stage feature ablation; no additional GAN fits."""
from pathlib import Path
import sys,json
import run_experiment as ex
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
from pm25_pipeline_v2 import load_frames
from evaluate_pm25_predictions_v2 import evaluate
from full_environment_gan import PREDICTORS
from audit_patent_core_20261020 import ROOT,OUT
from run_patent_core_repair_20261020 import SEEDS,ARMS

def main():
    out=OUT/"feature_screen_ablation";out.mkdir(exist_ok=False)
    protocol=dict(stage="Exploratory stage2 after observing stage1; not independent confirmation.",
                  rationale="Test whether Pearson/VIF linear filtering removes useful inputs for the nonlinear HGB estimator.",
                  frozen_models="HGB200,15 leaves,learning rate.05,L2=1; same original seeds and synthetic rows.",
                  new_GAN_fits=0,new_HGB_fits=12,features=PREDICTORS,
                  comparison="Original six-feature outputs versus twenty same-day environmental features.",
                  patent_extension="Retain original Pearson/VIF selection for AP; test all environments in downstream estimator. DI/RI remain.",
                  task="same_day_estimation",numeric_cap="2021-02-21",
                  train_end="2018-02-21",eval_start="2018-03-01",eval_end="2019-02-28",
                  synthetic_quality_warning="Same UNSCREENED banks; quality-failing rows not admitted to a qualified model.",
                  adoption_criterion="Diagnostic only. No winner selected or deployed from this reused fold.")
    ex.dump_json(out/"protocol_before_fit.json",protocol)
    cs=load_frames(ROOT/"data/multicity_training_prefix_20261018")["长沙"]
    train=ex.engineer(cs.loc[cs.Date<="2018-02-21"].copy())
    val=ex.engineer(cs.loc[cs.Date.between("2018-03-01","2019-02-28")].copy())
    predictions=[]
    for seed in SEEDS:
        dest=out/f"seed_{seed}";dest.mkdir()
        for arm in ARMS:
            data=train
            if arm!="real_only":
                p=(OUT/f"seed_{seed}/quota_resample.csv" if arm=="quota_resample" else
                   OUT/f"seed_{seed}/{arm.removeprefix('GAN_')}/generated_unscreened.csv")
                data=pd.concat([train,pd.read_csv(p)],ignore_index=True)
            with threadpool_limits(limits=2):
                model=ex.model_factory("hgb",seed,{})
                model.fit(data[PREDICTORS],data.PM25)
                pred=model.predict(val[PREDICTORS])
            joblib.dump(model,dest/f"{arm}_HGB.joblib")
            predictions.extend(dict(date=d,fold="2018",seed=seed,arm=arm,predicted_pm25=float(p)) for d,p in zip(val.Date,pred))
    pd.DataFrame(predictions).to_csv(out/"predictions.csv",index=False)
    spec=json.loads((OUT/"evaluation_specification.json").read_text(encoding="utf-8"))
    evaluate(out/"predictions.csv",OUT/"reference.csv",out/"evaluation",spec)
    print(pd.read_csv(out/"evaluation/mean_seed_metrics.csv").to_string(index=False))
    ex.dump_json(out/"completion.json",dict(new_GAN_fits=0,new_HGB_fits=12,completed=True))

if __name__=="__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
