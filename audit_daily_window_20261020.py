"""Compare two calendar conventions; diagnostic only, no shifted model curves."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,hashlib,io
import pandas as pd
import numpy as np
import requests
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'outputs/rethink_identifiability_20261020/external_reference_check'
OUT=BASE/'daily_window_diagnostic';assert not OUT.exists();OUT.mkdir();(OUT/'raw').mkdir()
plan=json.loads((BASE/'protocol_before_download.json').read_text(encoding='utf-8'));dates=plan['all_requested_dates']
needed=sorted(set((pd.Timestamp(d)+pd.Timedelta(days=k)).strftime('%Y-%m-%d') for d in dates for k in [-1,0,1]));assert max(needed)<='2021-02-21'
protocol=dict(reason='Initial cross-source discrepancies may reflect calendar averaging. Diagnose on ALL prespecified tail, regional, monthly-control dates.',
    offsets_hours=[-8,0,8],meaning='window for date d begins d+offset hours, using archive hour stamps as recorded; end excluded after24h.',
    convention_note='Timezone labels on archive page are not certified here. +8 compatible with a UTC-day/BJT-day difference, not proof of upstream clock.',
    min_valid_unique_hours=20,labels_replaced=0,predictions_shifted=0,new_fits=0,dates=dates,requested_support_dates=needed,
    posthoc_diagnostic=True,no_selective_date_exclusion=True)
(OUT/'protocol_before_download.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
def fetch(d):
    stamp=d.replace('-','');url=f'https://quotsoft.net/air/data/china_cities_{stamp}.csv';prior=BASE/'raw'/f'china_cities_{stamp}.csv';dest=OUT/'raw'/prior.name
    rec=dict(date=d,url=url,reused=prior.exists())
    try:
        if prior.exists():blob=prior.read_bytes();path=prior
        else:
            r=requests.get(url,timeout=30);rec['status']=r.status_code
            if r.status_code!=200:return rec,None
            blob=r.content;dest.write_bytes(blob);path=dest
        rec.update(path=str(path.resolve()),sha256=hashlib.sha256(blob).hexdigest())
        f=pd.read_csv(io.BytesIO(blob));assert set(f.date.astype(str))=={stamp};assert not f.duplicated(['hour','type']).any()
        f['timestamp']=pd.Timestamp(d)+pd.to_timedelta(f.hour,unit='h');rec['parsed']=True
        return rec,f[['timestamp','type','长沙','湘潭','株洲']]
    except Exception as e:rec['error']=repr(e);return rec,None
with ThreadPoolExecutor(max_workers=4) as p:result=list(p.map(fetch,needed))
(OUT/'download_receipts.json').write_text(json.dumps([r for r,f in result],ensure_ascii=False,indent=2),encoding='utf-8')
data=pd.concat([f for r,f in result if f is not None],ignore_index=True)
assert not data.duplicated(['timestamp','type']).any()
prefix={c:pd.read_csv(ROOT/f'data/multicity_training_prefix_20261018/{c}.csv',float_precision='round_trip').set_index('Date') for c in ['长沙','湘潭','株洲']}
rows=[]
for d in dates:
    for offset in [-8,0,8]:
        start=pd.Timestamp(d)+pd.Timedelta(hours=offset);end=start+pd.Timedelta(hours=24)
        f=data[(data.timestamp>=start)&(data.timestamp<end)]
        for c in prefix:
            for key,var in [('PM2.5','PM25'),('NO2','NO2')]:
                vals=f[f.type==key][c].dropna();truth=float(prefix[c].loc[d,var])
                rows.append(dict(date=d,city=c,variable=var,offset=offset,n_hours=len(vals),adequate=len(vals)>=20,archive_hour_mean=vals.mean(),
                    final_value=truth,difference=truth-vals.mean(),monthly_control=d in plan['monthly_controls'],positive_tail=d in plan['tail_dates']))
f=pd.DataFrame(rows);f.to_csv(OUT/'all_windows.csv',index=False,encoding='utf-8-sig')
# Paired calendar comparison only on days adequately covered under ALL conventions.
eligible=f.groupby(['date','city','variable']).adequate.all();f['paired_adequate']=[eligible.loc[d,c,v] for d,c,v in zip(f.date,f.city,f.variable)]
stats=[]
for (city,var,offset),g in f.groupby(['city','variable','offset']):
    for name,mask in [('all',g.paired_adequate),('monthly_controls',g.paired_adequate&g.monthly_control),('positive_tail',g.paired_adequate&g.positive_tail)]:
        z=g[mask];stats.append(dict(city=city,variable=var,offset=offset,group=name,n=len(z),MAE=z.difference.abs().mean(),RMSE=np.sqrt(np.mean(z.difference**2)),median_abs=z.difference.abs().median(),max_abs=z.difference.abs().max()))
pd.DataFrame(stats).to_csv(OUT/'paired_summary.csv',index=False,encoding='utf-8-sig')
(OUT/'complete.json').write_text(json.dumps(dict(completed=True,new_fits=0,label_replacements=0,curve_shifts=0,requested_dates=len(needed),parsed_dates=sum(r.get('parsed',False) for r,_ in result),cap=max(needed)),indent=2),encoding='utf-8')
print(pd.DataFrame(stats).query("city=='长沙' and variable=='PM25'").to_string(index=False))
print(f[(f.city=='长沙')&(f.variable=='PM25')&f.positive_tail][['date','offset','n_hours','final_value','archive_hour_mean','difference']].to_string(index=False))
