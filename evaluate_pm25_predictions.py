"""Evaluate saved estimates against a separate reference using exact date joins.

Project scope is deliberately capped to the already opened historical folds.
Reference CSV: date, fold, reference_pm25. Prediction CSV: date, fold, seed,
arm, predicted_pm25. Embedded observed_pm25 is not used as the reference.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pm25_evaluation import REFERENCE_KINDS, align_by_date, scores

CAP = '2021-02-21'

def read_capped(path):
    # Inspect date labels before loading any numerical columns.
    labels=pd.read_csv(path,usecols=['date'],dtype=str)
    dt=pd.to_datetime(labels.date,errors='raise')
    if dt.isna().any() or (dt>pd.Timestamp(CAP)).any():
        raise ValueError(f'Only previously opened dates <= {CAP} are permitted')
    f=pd.read_csv(path,float_precision='round_trip',dtype={'fold':str})
    if len(f)!=len(labels) or not f.date.equals(labels.date):raise ValueError('Date labels changed while reading input')
    return f

def evaluate(prediction_path,reference_path,output,reference_kind,day_window,threshold=75.,provenance_evidence=None):
    prediction_path=Path(prediction_path);reference_path=Path(reference_path);output=Path(output)
    before={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [prediction_path,reference_path]}
    predictions=read_capped(prediction_path);reference=read_capped(reference_path)
    if predictions[['seed','arm','fold']].isna().any().any() or reference.fold.isna().any():raise ValueError('Missing group identifiers')
    if set(predictions.fold)!=set(reference.fold):raise ValueError('Reference/prediction fold coverage differs')
    metrics=[];events=[]
    for (seed,arm,fold),part in predictions.groupby(['seed','arm','fold']):
        ref=reference[reference.fold.eq(fold)]
        aligned=align_by_date(ref,part)
        m,e=scores(aligned.date,aligned.reference_pm25,aligned.predicted_pm25,reference_kind=reference_kind,
            day_window=day_window,threshold=threshold,provenance_evidence=provenance_evidence)
        key=dict(seed=int(seed),arm=arm,fold=fold)
        metrics.append(dict(**key,**m));events.extend(dict(**key,**r) for r in e)
    if not metrics:raise ValueError('No prediction groups')
    for p,h in before.items():
        if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise ValueError('Input changed during evaluation')
    output.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(metrics).to_csv(output/'fold_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(output/'event_metrics.csv',index=False)
    receipt=dict(completed=True,groups=len(metrics),events=len(events),source_sha256=before,numeric_cap=CAP,
        reference_kind=reference_kind,day_window=day_window,threshold=threshold,provenance_evidence=provenance_evidence,
        exact_date_join=True,embedded_reference_column_ignored=True,training_runs=0,
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scoring_module_sha256=hashlib.sha256(Path(__file__).with_name('pm25_evaluation.py').read_bytes()).hexdigest())
    (output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return receipt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    p.add_argument('--reference-kind',required=True,choices=sorted(REFERENCE_KINDS));p.add_argument('--day-window',required=True)
    p.add_argument('--threshold',type=float,default=75.);p.add_argument('--provenance-evidence')
    a=p.parse_args()
    print(json.dumps(evaluate(a.predictions,a.reference,a.output,a.reference_kind,a.day_window,a.threshold,a.provenance_evidence),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
