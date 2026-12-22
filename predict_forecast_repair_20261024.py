"""Audited forecast CLI: refuse models trained after the requested issue date."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import forecast_repair_20261024 as d


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def validate_request(model_path, target_date, fold, arm, seed=42):
    """Validate frozen fold provenance BEFORE deserializing a model or loading data."""
    q=pd.Timestamp(target_date)
    if pd.isna(q) or q != q.normalize() or q.tz is not None:
        raise ValueError('Target must be a timezone-naive daily date label')
    if q > pd.Timestamp(d.prior.CAP):
        raise ValueError('Research numeric access cap is 2021-02-21')
    protocol=_json(d.OUT/'protocol_before_training.json')
    folds={str(f[0]): f for f in protocol['folds']}
    if str(fold) not in folds:
        raise ValueError('Unknown frozen fold')
    _,cutoff,start,stop=folds[str(fold)]
    if not pd.Timestamp(start) <= q <= pd.Timestamp(stop):
        raise ValueError('Target is outside the model frozen evaluation fold; earlier training dates are forbidden')
    # This protocol leaves a full temporal embargo after training.
    if not pd.Timestamp(cutoff)+pd.Timedelta(hours=23) < q:
        raise ValueError('Model training source cutoff is not earlier than issue time')
    ledger=_json(d.OUT/'fit_ledger.json')
    items=[r for r in ledger if str(r['fold'])==str(fold) and r['arm']==arm and r['seed']==seed]
    if len(items)!=1:
        raise ValueError('Model is not uniquely identified in the frozen fit ledger')
    item=items[0]
    path=Path(model_path).resolve() if model_path is not None else Path(item['path']).resolve()
    if path!=Path(item['path']).resolve():
        raise ValueError('Supplied model does not match the selected fold/arm/seed ledger')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise ValueError('Model hash differs from frozen fit ledger')
    return q,item,path


def forecast_one(target_date, fold='2020', arm='M_process', seed=42,
                 model_path=None, frame=None, source_times=None):
    q,item,path=validate_request(model_path,target_date,fold,arm,seed)
    if frame is None:
        frame,source_times=d.prior.load()
    dates=pd.to_datetime(frame.Date)
    if dates.max()>pd.Timestamp(d.prior.CAP):
        raise ValueError('Supplied frame exceeds research date cap')
    match=np.flatnonzero(dates.eq(q))
    if len(match)!=1:
        raise ValueError('Unique target date required in complete daily calendar')
    i=int(match[0]);visible=frame.copy()
    visible.loc[dates.ge(q),d.prior.FULL+d.prior.NEIGH]=np.nan
    x,_=d.make_inputs(visible);cal=d.calendar(visible,source_times,x)
    if bool(cal.target_available.iloc[i]):
        raise AssertionError('Inference target was not hidden')
    if not bool(cal.input_available.iloc[i]):
        raise ValueError('Historical timeline or all recent PM values unavailable')
    model=joblib.load(path)
    if list(model.feature_names_in_)!=item['columns']:
        raise ValueError('Model feature schema differs from ledger')
    with threadpool_limits(limits=2):
        p=float(max(0,model.predict(x.iloc[[i]][item['columns']])[0]))
    return dict(target_date=str(q.date()),issue_time=str(q),fold=str(fold),arm=arm,seed=seed,
                predicted_pm25=p,model_path=str(path),model_sha256=item['sha256'],
                development_only=True,model_adoption_status='candidate_not_accepted',
                interface_scope='Recorded historical evaluation fold; target row must exist in the uninterrupted calendar and its observed values are hidden',
                target_and_future_observations_hidden=True,
                latest_input_day=str(cal.latest_input_day.iloc[i].date()),
                latest_buffered_available=str(cal.latest_buffered_available.iloc[i]),
                publication_buffer_hours=24,publication_latency_is_assumed=True)


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',required=True)
    parser.add_argument('--fold',default='2020',choices=['2018','2019','2020'])
    parser.add_argument('--arm',default='M_process')
    parser.add_argument('--seed',type=int,default=42,choices=[42,2026,3407])
    parser.add_argument('--model-path')
    args=parser.parse_args()
    try:
        result=forecast_one(args.date,args.fold,args.arm,args.seed,args.model_path)
    except (ValueError,KeyError,FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':
    main()
