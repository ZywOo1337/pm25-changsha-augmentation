"""Forecast one date with every target-day/future observed value removed."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import forecast_daily_pipeline_20261022 as data

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_daily_pilot_20261022'

def forecast_one(model_path,frame,source_times,target_date):
    date=pd.Timestamp(target_date)
    matches=np.flatnonzero(pd.to_datetime(frame.Date).eq(date))
    if len(matches)!=1:raise ValueError('Provide one complete-calendar target date')
    i=int(matches[0]);visible=frame.copy()
    visible.loc[i:,data.FULL+data.NEIGH]=np.nan
    model=joblib.load(model_path);columns=list(model.feature_names_in_)
    x=data.make_inputs(visible);calendar=data.availability(visible,source_times,x)
    assert not calendar.target_available.iloc[i]
    if not calendar.input_available.iloc[i]:
        raise ValueError('Historical inputs unavailable; target value is never used as a fallback')
    with threadpool_limits(limits=2):prediction=float(max(model.predict(x.iloc[[i]][columns])[0],0))
    return {'target_date':str(date.date()),'issue_time':str(date),
        'latest_input_date':str(calendar.latest_input_day.iloc[i].date()),
        'latest_raw_source':str(calendar.latest_raw_source.iloc[i]),
        'publication_buffer_hours':data.PUBLICATION_BUFFER_HOURS,
        'predicted_pm25':prediction,'target_day_values_present_at_inference':False,
        'feature_columns':len(columns),'publication_latency_is_assumed':True}

def verify_unknown_target():
    frame,times=data.load();pred=pd.read_csv(OUT/'predictions_full_calendar.csv',dtype={'fold':str},float_precision='round_trip');rows=[]
    for fold in data.FOLDS:
        g=pred[(pred.fold==fold[0])&(pred.arm=='H_full')&(pred.seed==42)&pred.evaluable].sort_values('date')
        chosen=g.iloc[np.linspace(0,len(g)-1,3,dtype=int)]
        for r in chosen.itertuples():
            result=forecast_one(OUT/f'fold_{fold[0]}/H_full.joblib',frame,times,r.date)
            assert abs(result['predicted_pm25']-r.predicted_pm25)<1e-10
            rows.append({'fold':fold[0],**result,'replay_difference':abs(result['predicted_pm25']-r.predicted_pm25)})
    receipt={'passed':True,'n_dates':len(rows),'all_current_and_future_observations_set_to_nan':True,
             'unknown_target_forecast_matches_saved_backtest':True,'results':rows}
    (OUT/'unknown_target_inference_checks.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'queried_dates':len(rows),'maximum_difference':max(x['replay_difference'] for x in rows)}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--date');p.add_argument('--fold',choices=['2018','2019','2020'],default='2020');p.add_argument('--arm',choices=list(data.FEATURE_SETS),default='H_full');a=p.parse_args()
    if a.verify:verify_unknown_target()
    else:
        if not a.date:p.error('Provide --date or --verify')
        if a.date>data.CAP:p.error('Research data-access cap remains2021-02-21')
        frame,times=data.load();print(json.dumps(forecast_one(OUT/f'fold_{a.fold}/{a.arm}.joblib',frame,times,a.date)))
