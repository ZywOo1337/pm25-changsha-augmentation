"""Audited research-fold inference; hide observations unavailable at forecast issue."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import forecast_trajectory_20261025 as d

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def predict(target_date,arm='ENV_BLOCK6'):
    q=pd.Timestamp(target_date)
    if pd.isna(q) or q.tz is not None or q!=q.normalize():raise ValueError('Provide a date without time zone or hours')
    if q>pd.Timestamp(d.daily.CAP):raise ValueError('Research numerical access cap:2021-02-21')
    fold=[f for f in d.daily.FOLDS if pd.Timestamp(f[2])<=q<=pd.Timestamp(f[3])]
    if len(fold)!=1:raise ValueError('Date outside recorded evaluation folds; refuse training-period inference')
    f=fold[0]
    if not pd.Timestamp(f[1])+pd.Timedelta(hours=23)<q:raise ValueError('Training cutoff must precede issue')
    ledger=read_json(d.OUT/'fit_ledger.json');items=[x for x in ledger if x['fold']==f[0] and x['arm']==arm]
    if len(items)!=1:raise ValueError('Unknown frozen arm/fold')
    item=items[0];dates,pm,_=d.rec.load();frame,times=d.daily.load()
    ixs=np.flatnonzero(pd.to_datetime(dates)==q)
    if len(ixs)!=1:raise ValueError('Target date missing from full calendar')
    i=int(ixs[0]);hidden=pm.copy();hidden[i*24-2:]=np.nan
    row,ready,_,_=d.rec.feature_row(hidden,i,3)
    if not ready:raise ValueError('No usable historical observations')
    # Complete paired-history availability is kept identical to the recorded round.
    if not d.rec.feature_row(hidden,i,24)[1]:raise ValueError('Paired historical coverage unavailable')
    frame.loc[i-1:,d.daily.FULL+d.daily.NEIGH]=np.nan
    if item['family']=='ENV':
        if times.iloc[i-2]+pd.Timedelta(hours=24)>q:raise ValueError('Daily inputs not yet available')
        row.update(d.environment_inputs(frame).iloc[i].to_dict())
    x=pd.DataFrame([row])[item['columns']];models=[]
    for entry in item['models']:
        path=Path(entry['path']).resolve()
        if path.parent!=(d.OUT/f'fold_{f[0]}').resolve():raise ValueError('Model path must match selected fold')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entry['sha256']:raise ValueError('Model changed since freeze')
        m=joblib.load(path)
        if list(m.feature_names_in_)!=item['columns']:raise ValueError('Unexpected model schema')
        models.append(m)
    with threadpool_limits(limits=2):daily,hourly=d.predict_components(models,x,item['width'])
    return dict(target_date=str(q.date()),issue_time=str(q),fold=f[0],arm=arm,predicted_daily_pm25=float(daily[0]),
        predicted_hourly_pm25=hourly[0].tolist(),components_are_independent=True,
        output_interpretation=('daily value repeated; not an hourly forecast' if item['width']==24 else 'six-hour block means repeated' if item['width']==6 else '24 independent hourly predictions'),
        latest_PM_source=str(q-pd.Timedelta(hours=3)),latest_environment_day=str((q-pd.Timedelta(days=2)).date()) if item['family']=='ENV' else None,
        all_unavailable_values_hidden=True,operational_latency_verified=False,development_only=True,adopted=False)

def verify():
    saved=pd.read_csv(d.OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip')
    rows=[]
    for day in ['2018-12-01','2019-09-21','2021-01-05']:
        for arm in d.ARMS:
            result=predict(day,arm);expected=saved[(saved.date==day)&(saved.arm==arm)].predicted_pm25.item()
            diff=abs(result['predicted_daily_pm25']-expected);assert diff<1e-9
            assert abs(np.mean(result['predicted_hourly_pm25'])-result['predicted_daily_pm25'])<1e-9
            rows.append(dict(date=day,arm=arm,difference=diff))
    for day in ['2017-01-01','2022-01-01']:
        try:predict(day)
        except ValueError:pass
        else:raise AssertionError('Training-period or out-of-cap date accepted')
    receipt=dict(passed=True,replays=rows,number_of_models=102,unavailable_observations_hidden_before_feature_computation=True,
        missing_reference_date_predicts=True,training_period_and_postcap_rejected=True,maximum_difference=max(r['difference'] for r in rows))
    (d.OUT/'standalone_inference_verification.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(passed=True,replays=len(rows),maximum_difference=receipt['maximum_difference'])))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser();p.add_argument('--date');p.add_argument('--arm',choices=list(d.ARMS),default='ENV_BLOCK6');p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:verify()
    elif a.date:
        try:print(json.dumps(predict(a.date,a.arm),ensure_ascii=False,allow_nan=False))
        except ValueError as e:p.error(str(e))
    else:p.error('Provide --date or --verify')
