"""Fixed whole-prefix acquisition of independent co-pollutant inputs.
No target replacement; no requests after 2021-02-21; public downloads only.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import requests,pandas as pd,numpy as np,json,hashlib,io,threading,time
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/copollutant_information_20261020'
CITIES=['长沙','湘潭','株洲'];TYPES=['CO','SO2','NO2','O3']
DATES=pd.date_range('2015-03-01','2021-02-21').strftime('%Y-%m-%d').tolist()
OLD=ROOT/'outputs/rethink_identifiability_20261020/external_reference_check'
LOCAL=threading.local()
def sha(b):return hashlib.sha256(b).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def fetch(date,cache):
    name=f'china_cities_{date.replace("-","")}.csv';dest=OUT/'raw'/name
    receipt=OUT/'requests'/f'{date}.json'
    if receipt.exists():return json.loads(receipt.read_text(encoding='utf-8'))
    rec=dict(date=date,url=f'https://quotsoft.net/air/data/{name}')
    try:
        if name in cache:
            body=cache[name].read_bytes();rec.update(status=200,reused_path=str(cache[name]))
        elif dest.exists():body=dest.read_bytes();rec.update(status=200,reused_path=str(dest))
        else:
            if not hasattr(LOCAL,'session'):LOCAL.session=requests.Session()
            for attempt in range(2):
                try:
                    response=LOCAL.session.get(rec['url'],timeout=(15,45))
                    if response.status_code>=500 and attempt==0:continue
                    response.raise_for_status();body=response.content;rec.update(status=response.status_code);break
                except requests.RequestException:
                    if attempt:raise
            dest.write_bytes(body)
        f=pd.read_csv(io.BytesIO(body),usecols=lambda c:c in ['date','hour','type']+CITIES,encoding='utf-8-sig')
        assert set(f.date.astype(str))=={date.replace('-','')}
        assert f.hour.between(0,23).all() and not f.duplicated(['hour','type']).any()
        rows=[]
        for city in CITIES:
            for typ in TYPES:
                z=pd.to_numeric(f.loc[f.type.eq(typ),city],errors='coerce');valid=z[np.isfinite(z)&(z>=0)]
                n=len(valid);rows.append(dict(date=date,city=city,pollutant=typ,valid_hours=n,available=n>=20,
                  daily_mean=float(valid.mean()) if n>=20 else None,partial_mean_NOT_input=float(valid.mean()) if n else None))
        rec.update(parsed=True,sha256=sha(body),bytes=len(body),rows=rows)
    except Exception as e:rec.update(parsed=False,error=repr(e),rows=[dict(date=date,city=c,pollutant=t,valid_hours=0,available=False,daily_mean=None,partial_mean_NOT_input=None) for c in CITIES for t in TYPES])
    dump(receipt,rec);return rec
def main():
    OUT.mkdir(exist_ok=True);(OUT/'raw').mkdir(exist_ok=True);(OUT/'requests').mkdir(exist_ok=True)
    protocol=OUT/'acquisition_protocol_before_download.json'
    if not protocol.exists():dump(protocol,dict(time=datetime.now(timezone.utc).isoformat(),dates=DATES,cap='2021-02-21',
      reason='Patent S01 includes CO/SO2/O3 absent or proxy-only in current input. Test new independent covariates, not a new label.',
      source='https://quotsoft.net/air/; third-party CNEMC realtime archive, not certified audited daily observations',
      variables=TYPES,cities=CITIES,units='CO mg/m3; other3 ug/m3; do not mix CO with RI',
      daily_window='Same file date, labelled hours00..23. No +6h/next-day windows; final-table daily convention remains unknown.',
      coverage='At least20 unique nonnegative finite hourly values per city-variable; otherwise feature missing. This is a fixed research coverage rule, not certification.',
      handling='All original target labels and all evaluation dates retained. Train-only feature medians plus per-variable availability fraction. Never impute/replace target or include own current PM/AQI.',
      downloads='4workers, bounded retries; reuse previous byte-preserved files; persist failures. Full historical prefix, not peak dates only.',
      no_model_fits=True,no_new_GAN=True,upstream_preprocessing_unavailable=True))
    cache={p.name:p for p in OLD.rglob('china_cities_*.csv') if p.is_file()}
    results=[];start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        fs=[pool.submit(fetch,d,cache) for d in DATES]
        for i,f in enumerate(as_completed(fs),1):
            results.append(f.result())
            if i%100==0:print(json.dumps(dict(done=i,total=len(DATES),parsed=sum(r['parsed'] for r in results),seconds=round(time.time()-start))),flush=True)
    results=sorted(results,key=lambda r:r['date'])
    pd.DataFrame([row for rec in results for row in rec['rows']]).to_csv(OUT/'daily_copollutants.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'download_manifest.json',[{k:v for k,v in r.items() if k!='rows'} for r in results])
    dump(OUT/'acquisition_complete.json',dict(requested=len(DATES),parsed=sum(r['parsed'] for r in results),failed=sum(not r['parsed'] for r in results),
      maximum_date=max(DATES),seconds=time.time()-start,targets_changed=0,fits=0,script_sha256=sha(Path(__file__).read_bytes())))
    print('acquisition complete',flush=True)
if __name__=='__main__':main()
