"""Strict experiment-grid evaluation. Historical evaluators remain unchanged."""
from pathlib import Path
from itertools import product
import argparse,json,hashlib
import numpy as np,pandas as pd
from pm25_pipeline_v2 import daily_dates,CAP
from pm25_evaluation import scores,align_by_date

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(path):
    dates=pd.read_csv(path,usecols=['date'],dtype=str)
    # Validate unique date labels without rejecting legitimate model repetitions.
    daily_dates(sorted(set(dates.date)))
    frame=pd.read_csv(path,float_precision='round_trip',dtype={'fold':str,'arm':str})
    if frame.date.tolist()!=dates.date.tolist():raise ValueError('Input changed between reads')
    return frame

def validate_grid(pred,ref,spec):
    if spec['numeric_cap']!=CAP:raise ValueError('Unexpected access cap')
    seeds=spec['seeds'];arms=spec['arms'];folds=[str(r['fold']) for r in spec['folds']]
    if not seeds or not arms or not folds:raise ValueError('Nonempty planned model grid required')
    if any(not isinstance(s,int) or isinstance(s,bool) for s in seeds) or len(set(seeds))!=len(seeds):raise ValueError('Planned seeds must be unique integers')
    if len(set(arms))!=len(arms) or len(set(folds))!=len(folds):raise ValueError('Duplicate planned groups')
    if pred[['seed','arm','fold']].isna().any().any() or ref[['date','fold','reference_pm25']].isna().any().any():raise ValueError('Missing identifier/reference')
    s=pd.to_numeric(pred.seed,errors='raise').to_numpy(float)
    if not np.isfinite(s).all() or not np.equal(s,np.floor(s)).all():raise ValueError('Seed must be an integer, not silently truncated')
    actual={(int(s),str(a),str(f)) for s,a,f in pred[['seed','arm','fold']].itertuples(index=False,name=None)}
    expected=set(product(seeds,arms,folds))
    if actual!=expected:raise ValueError(f'Model grid differs: missing={sorted(expected-actual)}, unexpected={sorted(actual-expected)}')
    if pred.duplicated(['seed','arm','fold','date']).any():raise ValueError('Duplicate model/date row')
    if ref.date.duplicated().any():raise ValueError('Reference dates overlap folds or repeat')
    if set(ref.fold)!=set(folds):raise ValueError('Reference fold set differs from plan')
    for fold in spec['folds']:
        expected_dates=pd.date_range(fold['start'],fold['end']).strftime('%Y-%m-%d').tolist()
        if expected_dates[-1]>CAP:raise ValueError('Plan exceeds access cap')
        r=ref[ref.fold.eq(str(fold['fold']))]
        if sorted(r.date.tolist())!=expected_dates:raise ValueError('Reference date coverage differs from fixed plan')
        for seed,arm in product(seeds,arms):
            g=pred[(pred.seed==seed)&pred.arm.eq(arm)&pred.fold.eq(str(fold['fold']))]
            if sorted(g.date.tolist())!=expected_dates:raise ValueError('Incomplete model/date coverage')
    return len(expected)

def evaluate(prediction_path,reference_path,output,spec):
    paths=[Path(prediction_path),Path(reference_path)];before={str(p.resolve()):sha(p) for p in paths}
    pred,ref=[read(p) for p in paths];groups=validate_grid(pred,ref,spec);mm=[];ee=[];daily=[]
    for (seed,arm,fold),g in pred.groupby(['seed','arm','fold']):
        aligned=align_by_date(ref[ref.fold.eq(fold)],g)
        m,e=scores(aligned.date,aligned.reference_pm25,aligned.predicted_pm25,
            reference_kind=spec['reference_kind'],day_window=spec['day_window'],threshold=spec.get('threshold',75.))
        key=dict(seed=int(seed),arm=arm,fold=fold)
        mm.append(dict(**key,**m));ee.extend(dict(**key,**r) for r in e)
        for k,v in key.items():aligned[k]=v
        daily.append(aligned)
    daily=pd.concat(daily,ignore_index=True);metrics=pd.DataFrame(mm);pool=[]
    for (seed,arm),g in daily.groupby(['seed','arm']):
        er=g.predicted_pm25.to_numpy()-g.reference_pm25.to_numpy();hi=g.reference_pm25.to_numpy()>spec.get('threshold',75.)
        foldrows=metrics[(metrics.seed==seed)&metrics.arm.eq(arm)]
        row=dict(seed=int(seed),arm=arm,n=len(g),n_high=int(hi.sum()),rmse_all=float(np.sqrt(np.mean(er**2))),
            rmse_high=float(np.sqrt(np.mean(er[hi]**2))) if hi.any() else None,
            rmse_clean=float(np.sqrt(np.mean(er[~hi]**2))) if (~hi).any() else None)
        for k in ['n_observed_events','n_missed_events','n_false_predicted_events','n_matched_events','matched_peak_time_absolute_error_sum']:
            row[k]=int(foldrows[k].sum())
        row['matched_peak_time_mae']=row['matched_peak_time_absolute_error_sum']/row['n_matched_events'] if row['n_matched_events'] else None
        pool.append(row)
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    metrics.to_csv(out/'fold_metrics.csv',index=False)
    pd.DataFrame(ee,columns=list(ee[0]) if ee else ['seed','arm','fold','event_id','matched','peak_offset_days']).to_csv(out/'event_metrics.csv',index=False)
    daily.to_csv(out/'aligned_reference_and_prediction.csv',index=False)
    pool=pd.DataFrame(pool);pool.to_csv(out/'pooled_metrics.csv',index=False)
    pool.groupby('arm').mean(numeric_only=True).drop(columns='seed').to_csv(out/'mean_seed_metrics.csv')
    for p,h in before.items():
        if sha(p)!=h:raise ValueError('Input changed during evaluation')
    receipt=dict(completed=True,planned_grid_complete=True,groups=groups,training_runs=0,sources=before,specification=spec,
        evaluator_sha256=sha(__file__),metric_aggregation='RMSE from all days within seed; average seed metrics separately; event counts summed across fixed folds')
    (out/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True);p.add_argument('--spec',required=True)
    args=p.parse_args();s=json.loads(Path(args.spec).read_text(encoding='utf-8'));print(json.dumps(evaluate(args.predictions,args.reference,args.output,s),ensure_ascii=False))
