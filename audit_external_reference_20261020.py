"""Read-only cross-source check. Never replaces labels or retrains models."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import hashlib,json,io
import requests
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/rethink_identifiability_20261020/external_reference_check'
assert not OUT.exists();OUT.mkdir();(OUT/'raw').mkdir()
tails=['2018-09-18','2018-11-30','2018-12-26','2019-08-22','2019-09-21','2019-11-05','2019-11-06','2021-02-11']
regional=['2018-12-01','2021-01-05']
controls=pd.date_range('2018-03-01','2021-02-01',freq='MS')+pd.Timedelta(days=14)
windows=sorted(set((pd.Timestamp(d)+pd.Timedelta(days=offset)).strftime('%Y-%m-%d') for d in tails+regional for offset in [-1,0,1]))
dates=sorted(set(windows)|set(controls.strftime('%Y-%m-%d')));assert max(dates)<='2021-02-21'
protocol=dict(time=datetime.now(timezone.utc).isoformat(),source='https://quotsoft.net/air/',
    origin_claim='Collector archive says sourced from CNEMC realtime release. Mirror, not an independently certified official audited daily series.',
    urls='https://quotsoft.net/air/data/china_cities_[YYYYMMDD].csv',
    tail_dates=tails,regional_control_dates=regional,windows_plusminus1=windows,monthly_controls=controls.strftime('%Y-%m-%d').tolist(),
    all_requested_dates=dates,date_count=len(dates),no_model_fit=True,no_label_replacement=True,
    summaries='Each city: mean/count/min/max of PM2.5 hourly, and PM2.5_24h at23 separately. Also NO2 hourly mean and O3_8h_24h at23; do not conflate daily averaging conventions.',
    quality='Require >=20 unique valid hours for an available-hour PM mean to be considered adequately covered here, not official certification. Record counts/missingness. Keep every request/status.',
    thresholds='Report all absolute differences; descriptive flags >5 and >25 ug/m3, not automatic correction or point exclusion.')
(OUT/'protocol_before_download.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
def fetch(date):
    stamp=date.replace('-','');url=f'https://quotsoft.net/air/data/china_cities_{stamp}.csv'
    rec=dict(date=date,url=url)
    try:
        r=requests.get(url,timeout=30);rec.update(status=r.status_code,bytes=len(r.content))
        if r.status_code!=200:return rec,[]
        dest=OUT/'raw'/f'china_cities_{stamp}.csv';dest.write_bytes(r.content);rec['sha256']=hashlib.sha256(r.content).hexdigest()
        f=pd.read_csv(io.BytesIO(r.content),encoding='utf-8-sig')
        assert set(f.date.astype(str))=={stamp};assert f.hour.between(0,23).all();assert not f.duplicated(['hour','type']).any()
        rows=[]
        for city in ['长沙','湘潭','株洲']:
            assert city in f
            p=f[f.type=='PM2.5'].set_index('hour')[city].dropna();assert not p.index.duplicated().any()
            h=f[(f.type=='PM2.5_24h')&(f.hour==23)][city].dropna()
            no=f[f.type=='NO2'][city].dropna();o=f[(f.type=='O3_8h_24h')&(f.hour==23)][city].dropna()
            rows.append(dict(date=date,city=city,hour_count=len(p),hourly_mean=p.mean(),hourly_min=p.min(),hourly_max=p.max(),
                pm24h_at23=h.iloc[0] if len(h)==1 else np.nan,NO2_hourly_mean=no.mean(),NO2_count=len(no),
                MDA8_at23=o.iloc[0] if len(o)==1 else np.nan,adequate_coverage=len(p)>=20))
        rec['parsed']=True;return rec,rows
    except Exception as e:rec['error']=repr(e);return rec,[]
with ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fetch,dates))
receipts=[r for r,_ in results];rows=[x for _,rr in results for x in rr]
(OUT/'download_receipts.json').write_text(json.dumps(receipts,ensure_ascii=False,indent=2),encoding='utf-8')
if not rows:raise RuntimeError('No usable external records; all failures retained')
f=pd.DataFrame(rows);prefixes={c:pd.read_csv(ROOT/f'data/multicity_training_prefix_20261018/{c}.csv',float_precision='round_trip').set_index('Date') for c in ['长沙','湘潭','株洲']}
for col in ['PM25','NO2','MDA8']:
    f['final_'+col]=[prefixes[c].loc[d,col] for d,c in zip(f.date,f.city)]
f['final_minus_hourly_mean']=f.final_PM25-f.hourly_mean;f['final_minus_24h_at23']=f.final_PM25-f.pm24h_at23
f['is_CS_positive_tail_date']=f.date.isin(tails);f['is_monthly_control']=f.date.isin(controls.strftime('%Y-%m-%d'));f['is_regional_peak_control']=f.date.isin(regional)
f.to_csv(OUT/'all_cross_source_comparisons.csv',index=False,encoding='utf-8-sig')
f[(f.city=='长沙')&f.is_CS_positive_tail_date].to_csv(OUT/'all8_tail_days.csv',index=False,encoding='utf-8-sig')
summary=[]
for city,g in f.groupby('city'):
    for category,mask in [('tail_dates',g.is_CS_positive_tail_date),('monthly_controls',g.is_monthly_control),('regional_peaks',g.is_regional_peak_control),('all_downloaded',np.ones(len(g),bool))]:
        a=g[mask];valid=a[a.adequate_coverage]
        summary.append(dict(city=city,group=category,n=len(a),adequate_days=len(valid),median_abs_difference=valid.final_minus_hourly_mean.abs().median(),
            difference_gt5=int((valid.final_minus_hourly_mean.abs()>5).sum()),difference_gt25=int((valid.final_minus_hourly_mean.abs()>25).sum())))
pd.DataFrame(summary).to_csv(OUT/'summary.csv',index=False,encoding='utf-8-sig')
(OUT/'complete.json').write_text(json.dumps(dict(completed=True,requested_dates=len(dates),parsed_dates=sum(r.get('parsed',False) for r in receipts),
    comparison_rows=len(f),max_requested_date=max(dates),new_fits=0,labels_replaced=0,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),ensure_ascii=False,indent=2),encoding='utf-8')
print(f[(f.city=='长沙')&f.is_CS_positive_tail_date][['date','final_PM25','hour_count','hourly_mean','hourly_max','pm24h_at23','final_minus_hourly_mean']].to_string(index=False))
print(pd.DataFrame(summary).to_string(index=False))
