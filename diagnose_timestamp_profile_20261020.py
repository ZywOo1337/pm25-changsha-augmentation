"""Post-hoc clock-convention diagnosis, never model alignment or label repair."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'outputs/rethink_identifiability_20261020/external_reference_check'
WIN=BASE/'daily_window_diagnostic'
OUT=BASE/'timestamp_profile';assert not OUT.exists();OUT.mkdir()
plan=json.loads((BASE/'protocol_before_download.json').read_text(encoding='utf-8'))
offsets=list(range(-12,13))
(OUT/'protocol_before_calculation.json').write_text(json.dumps(dict(
    reason='Follow-up after 3-window comparison; probe start/end-hour convention, explicitly posthoc.',
    offsets_hours=offsets,dates=plan['all_requested_dates'],primary_diagnostic='36 prechosen 15th-of-month controls, all cities, PM25 and NO2',
    coverage='Compare offsets only on dates with >=20 valid hours at ALL25 offsets for each city-variable.',
    no_prediction_shift=True,no_label_change=True,no_model_fits=True,no_claim_of_confirmed_upstream_timezone=True),ensure_ascii=False,indent=2),encoding='utf-8')
receipts=json.loads((WIN/'download_receipts.json').read_text(encoding='utf-8'));frames=[]
for r in receipts:
    if not r.get('parsed'):continue
    path=Path(r['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
    f=pd.read_csv(path);assert str(f.date.max())<='20210221';f['timestamp']=pd.to_datetime(f.date.astype(str))+pd.to_timedelta(f.hour,unit='h')
    frames.append(f[['timestamp','type','长沙','湘潭','株洲']])
data=pd.concat(frames,ignore_index=True);assert not data.duplicated(['timestamp','type']).any()
prefix={c:pd.read_csv(ROOT/f'data/multicity_training_prefix_20261018/{c}.csv',float_precision='round_trip').set_index('Date') for c in ['长沙','湘潭','株洲']}
rows=[]
for date in plan['all_requested_dates']:
    for offset in offsets:
        start=pd.Timestamp(date)+pd.Timedelta(hours=offset);f=data[(data.timestamp>=start)&(data.timestamp<start+pd.Timedelta(hours=24))]
        for city in prefix:
            for variable,key in [('PM25','PM2.5'),('NO2','NO2')]:
                value=f[f.type==key][city].dropna();final=float(prefix[city].loc[date,variable])
                rows.append(dict(date=date,city=city,variable=variable,offset=offset,n_hours=len(value),final_value=final,archive_mean=value.mean(),difference=final-value.mean(),monthly_control=date in plan['monthly_controls']))
d=pd.DataFrame(rows);cover=d.groupby(['date','city','variable']).n_hours.min().ge(20);d['common_coverage']=[cover.loc[date,c,v] for date,c,v in zip(d.date,d.city,d.variable)]
d.to_csv(OUT/'all_offset_diagnostics_NOT_model_predictions.csv',index=False,encoding='utf-8-sig')
stats=[]
for (city,var,offset),g in d[d.monthly_control&d.common_coverage].groupby(['city','variable','offset']):
    stats.append(dict(city=city,variable=var,offset=offset,n=len(g),MAE=g.difference.abs().mean(),RMSE=np.sqrt(np.mean(g.difference**2)),median_abs=g.difference.abs().median()))
s=pd.DataFrame(stats);s.to_csv(OUT/'monthly_control_profile.csv',index=False,encoding='utf-8-sig')
best=s.loc[s.groupby(['city','variable']).MAE.idxmin()];best.to_csv(OUT/'exploratory_minima_NOT_timezone_proof.csv',index=False,encoding='utf-8-sig')
(OUT/'complete.json').write_text(json.dumps(dict(complete=True,new_fits=0,labels_replaced=0,predictions_shifted=0,rows=len(d)),indent=2),encoding='utf-8')
print(best.to_string(index=False))
print(d[(d.city=='长沙')&(d.variable=='PM25')&d.date.isin(plan['tail_dates'])&d.offset.eq(7)][['date','n_hours','final_value','archive_mean','difference']].to_string(index=False))
