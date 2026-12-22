"""Fixed-cycle, modest-load GFS pilot. No real-time-availability claim.

Archive NCSS requests retrieve only 4 fixed valid times from one historical
forecast cycle per target date. Every request is logged, failed dates stay
missing, and no future observation or later forecast cycle is substituted.
"""
from pathlib import Path
from datetime import datetime,timedelta,timezone
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from io import BytesIO
import hashlib,json,os,sys,time,threading
import numpy as np
import pandas as pd
import requests,xarray as xr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/forecast_gfs_coarse_pilot_20261027'
LEADS=(15,24,33,42)
VARS=['Planetary_Boundary_Layer_Height_surface','u-component_of_wind_height_above_ground','v-component_of_wind_height_above_ground','Relative_humidity_height_above_ground']
TRAIN_START='2017-01-01'; TRAIN_END='2018-02-20'; EVAL_START='2018-03-01'; EVAL_END='2019-02-28'; CAP='2021-02-21 23:00:00'
LOCK=threading.Lock();LOCAL=threading.local();CIRCUIT=threading.Event()
STATE={'consecutive_timeouts':0,'reason':None,'trip_utc':None}

def dump(path,obj):
    tmp=Path(str(path)+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare():
    OUT.mkdir(exist_ok=False);(OUT/'raw').mkdir();(OUT/'day_receipts').mkdir()
    protocol=dict(status='frozen_before_data_download_and_fit',date='2026-10-27',
      purpose='First time-window feasibility test: are same-cycle meteorological forecasts useful on identical eligible dates?',
      train_target_dates=[TRAIN_START,TRAIN_END],eval_target_dates=[EVAL_START,EVAL_END],numeric_cap_local=CAP,
      eval='One full prescribed development year, no date/peak/seed selection; already-reused historical development years, not independent final test.',
      task='D00 Asia/Shanghai issue; target PM samples D01..D+1 00. Cycle=(D-1)00UTC=issue-16h; actual historical release time not verified.',
      source='NCAR GDEX d084001 original historical GFS forecast, 0.25-degree, fixed single 00UTC cycle, never use analysis/later cycles.',
      leads=list(LEADS),temporal='Coarse 9h intervals: fixed linear interpolation f015,f024,f033,f042 onto target-hour leads17..40, not 3h-resolved and interpolation assumption is unverified; input metadata describes statistical process as unknown in sample files.',
      grid='Select exact 28.25N,113.00E grid point from NCSS. Grid is a regional proxy, not a verified city-weighted monitoring location.',
      variables='BLH surface metres, U and V 10m m/s, 2m RH %. Height coordinates selected by value; unit and grid validation required. BLH, U, V, RH approximated instantaneous; NCSS statistical process metadata unknown.',
      features='For each forecast target-hour compute WS=sqrt(U10^2+V10^2), forecast DI=BLH*WS. For 4 fixed 6h blocks take mean BLH, U, V, RH, WS and DI (24 features); daily mean of each (6 features). DI is a forecast near-surface ventilation proxy; mean hourly BLH*WS differs from daily BLH*WS in patent adapter; neither a conservation law.',
      availability='All 4 lead files must pass time, grid, variable, unit, finite and generating-process checks. Any missing/invalid lead yields entire GFS date unavailable for both arms and scoring. No fallback to weather observation or other cycle.',
      target='Same archive D01..D+1 00 daily target, complete 24 hours required for training; reference at least20h for primary evaluation, complete24 as sensitivity; invalid target never affects prediction availability.',
      arms=['matched train-only RATIO_SHAPE+CHEM_REGION baseline','same input plus30 GFS forecast features'],
      train='Same identical complete-GFS dates and complete24 labels in both arms, original HGB200 lr.05 max15 leaves L2=1 seed42; four independent retention heads, A² normalized weights, all 24h equal mean. No GAN or future measured weather in prediction inputs.',
      acceptance='At least overall RMSE 2% and high-RMSE 5% improvement with ordinary RMSE <=1% worse and missed/false/matched timing not worse versus matched no-GFS baseline; samples and results include all dates and missing dates, no picking seeds/date. Assess coverage and retain all failures. All further work still conditional on unknown actual publication time.',
      guard='Skip any target whose fetched forecast valid timestamp in Asia/Shanghai exceeds2021-02-21 23:00; never read or request those numeric data, including D=2021-02-21 f042.',
      operational_publication_verified=False,primary_reference='https://gdex.ucar.edu/datasets/d084001/',user_agent='pm25-research-fixed-cycle-pilot/1.0 (low-concurrency)',max_concurrency=4,
      retries='at most 2 attempts per missing lead per run; every attempt logged, timeout30 seconds; 429/5xx exponential retry; resumable cache exact time/lead and receipt per file')
    dump(OUT/'protocol_before_download.json',protocol)
    paths=[Path(__file__),ROOT/'forecast_retention_20261026.py',ROOT/'forecast_hourly_chem_20261027.py',ROOT/'forecast_trajectory_20261025.py',ROOT/'run_forecast_retention_20261026.py',ROOT/'outputs/forecast_hourly_chem_20261027/independent_verification.json',ROOT/'outputs/forecast_hourly_chem_20261027/predictions_full_calendar.csv',ROOT/'diagnostics/daily_provenance_20261021/source_arrays.npz']
    paths += [ROOT/'data/archived_day_reference_v1_20261021'/f'{c}.csv' for c in ['长沙','湘潭','株洲']]
    paths += [ROOT/'data/multicity_training_prefix_20261018/长沙.csv']
    dump(OUT/'protected_sources.json',{str(p):sha(p) for p in paths})
    all_dates=list(pd.date_range(TRAIN_START,TRAIN_END))+list(pd.date_range(EVAL_START,EVAL_END))
    rows=[]
    for day in all_dates:
        date=day.strftime('%Y-%m-%d');cycle=(day-pd.Timedelta(days=1)).strftime('%Y%m%d')
        rows.append(dict(target_date=date,phase='train' if date<=TRAIN_END else 'evaluation',cycle_utc=cycle+'T00:00:00Z',issue_utc=(day-pd.Timedelta(hours=8)).strftime('%Y-%m-%dT%H:%M:%SZ'),requested_leads=list(LEADS)))
    dump(OUT/'requested_dates.json',rows)
    print('Protocol frozen:',len(rows),'target days;',len(rows)*len(LEADS),'planned requests',flush=True)

def session():
    if not hasattr(LOCAL,'session'):
        LOCAL.session=requests.Session();LOCAL.session.headers['User-Agent']='pm25-research-fixed-cycle-pilot/1.0'
    return LOCAL.session

def payload(raw,cycle,valid):
    if not raw.startswith((b'CDF',b'\x89HDF')):raise ValueError('Not netCDF')
    with xr.open_dataset(BytesIO(raw),engine='scipy') as ds:
        ds.load();assert ds.attrs.get('Type_of_generating_process')=='Forecast'
        ref=np.datetime64(ds.reftime.values,'ns');expected=np.datetime64(cycle.replace(tzinfo=None),'ns');assert ref==expected
        target=np.datetime64(valid.replace(tzinfo=None),'ns')
        times=[np.datetime64(ds[c].values[0],'ns') for c in ds.coords if c.startswith('time')];assert times and all(t==target for t in times)
        lat=ds.latitude.values;lon=ds.longitude.values;assert np.any(np.isclose(lat,28.25,atol=1e-8)) and np.any(np.isclose(lon,113.,atol=1e-8))
        values=[];units=[];proc=[]
        for var,expected_unit,height in zip(VARS,['m','m/s','m/s','%'],[None,10.,10.,2.]):
            if var not in ds:raise ValueError('missing '+var)
            da=ds[var];unit=da.attrs.get('units');units.append(unit);assert unit==expected_unit,(var,unit)
            proc.append(da.attrs.get('Grib2_Statistical_Process_Type','missing'))
            da=da.sel(latitude=28.25,longitude=113.,method=None)
            h=[v for v in da.dims if v.startswith('height_above_ground')]
            if height is not None:
                assert len(h)==1 and np.any(np.isclose(da[h[0]].values,height))
                da=da.sel({h[0]:height})
            assert da.size==1
            value=float(da.values.reshape(-1)[0]);assert np.isfinite(value);values.append(value)
        if values[0]<0 or not 0<=values[3]<=100:raise ValueError('invalid BLH/RH domain')
        return values,units,proc

def log_attempt(record):
    with LOCK:
        with (OUT/'request_attempts.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')

def service_event(status_code=None,is_timeout=False,success=False):
    with LOCK:
        if success:STATE['consecutive_timeouts']=0
        elif is_timeout:STATE['consecutive_timeouts']+=1
        elif status_code is not None:STATE['consecutive_timeouts']=0
        reason=None
        if status_code==429 or (status_code is not None and 500<=status_code<=599):reason=f'HTTP {status_code}'
        elif STATE['consecutive_timeouts']>=3:reason='3 consecutive connection/read timeouts'
        if reason and not CIRCUIT.is_set():
            STATE['reason']=reason;STATE['trip_utc']=datetime.now(timezone.utc).isoformat();CIRCUIT.set()

def fetch_one(cycle,lead):
    valid=cycle+timedelta(hours=lead);local_valid=valid.astimezone(timezone(timedelta(hours=8)))
    if local_valid.replace(tzinfo=None)>datetime.fromisoformat(CAP):return {'status':'blocked_by_cap','lead':lead,'valid_utc':valid.isoformat()}
    cy=cycle.strftime('%Y%m%d');fn=f'gfs.0p25.{cy}00.f{lead:03d}';cached=OUT/'raw'/f'{fn}.nc';receipt=OUT/'raw'/f'{fn}.json'
    if cached.exists() and receipt.exists():
        r=json.loads(receipt.read_text(encoding='utf-8'))
        if r.get('sha256')==sha(cached):
            try:
                vals,units,proc=payload(cached.read_bytes(),cycle,valid)
                assert np.allclose(vals,r['values'],rtol=0,atol=0)
                if r.get('valid_local')!=local_valid.isoformat():
                    log_attempt(dict(event='local_time_receipt_fix',file=str(receipt),old_value=r.get('valid_local'),new_value=local_valid.isoformat(),source_utc_unchanged=True))
                    r['valid_local']=local_valid.isoformat();dump(receipt,r)
                return r
            except Exception as exc:log_attempt(dict(event='cache_invalid',file=str(cached),error=str(exc)))
    url=f'https://tds.gdex.ucar.edu/thredds/ncss/grid/files/g/d084001/{cy[:4]}/{cy}/{fn}.grib2'
    params=[('var',v) for v in VARS]+[('north','28.25'),('south','28.25'),('east','113'),('west','113'),('time',valid.strftime('%Y-%m-%dT%H:%M:%SZ')),('accept','netcdf')]
    for attempt in range(1,3):
        t=time.monotonic();r=dict(event='fetch',cycle_utc=cycle.isoformat(),valid_utc=valid.isoformat(),valid_local=local_valid.isoformat(),lead=lead,source_url=url,attempt=attempt,status='failed')
        if CIRCUIT.is_set():r.update(status='not_attempted_circuit',error=STATE['reason']);return r
        try:
            response=session().get(url,params=params,timeout=30);r.update(request_url=response.url,http_status=response.status_code,bytes=len(response.content))
            service_event(status_code=response.status_code,success=response.ok)
            response.raise_for_status()
            vals,units,proc=payload(response.content,cycle,valid);rawtmp=Path(str(cached)+'.tmp');rawtmp.write_bytes(response.content);os.replace(rawtmp,cached)
            r.update(status='verified',file=str(cached.relative_to(OUT)),sha256=sha(cached),values=vals,units=units,statistical_process=proc,point=[28.25,113.0],available_before_issue_verified=False)
            r['elapsed_seconds']=round(time.monotonic()-t,3);dump(receipt,r);log_attempt(r);time.sleep(.5);return r
        except Exception as e:
            if isinstance(e,(requests.exceptions.ReadTimeout,requests.exceptions.ConnectTimeout)):
                service_event(is_timeout=True)
            r.update(error=f'{type(e).__name__}: {e}',elapsed_seconds=round(time.monotonic()-t,3));log_attempt(r)
            if CIRCUIT.is_set():break
            if attempt==1:time.sleep(2**attempt)
    return r

def process_day(day):
    date=pd.Timestamp(day);cycle=(date-pd.Timedelta(days=1)).to_pydatetime().replace(tzinfo=timezone.utc)
    assert cycle==pd.Timestamp(date-pd.Timedelta(days=1)).to_pydatetime().replace(tzinfo=timezone.utc)
    assert (date-pd.Timedelta(hours=8)).to_pydatetime().replace(tzinfo=timezone.utc)-cycle==timedelta(hours=16)
    leads=[fetch_one(cycle,h) for h in LEADS];ok=all(x['status']=='verified' for x in leads)
    row=dict(target_date=str(date.date()),cycle_utc=cycle.isoformat(),issue_utc=(date-pd.Timedelta(hours=8)).isoformat()+'Z',complete=ok,leads=leads)
    if ok:
        raw=np.asarray([e['values'] for e in leads],float);hour=np.stack([np.interp(np.arange(17,41),LEADS,raw[:,k]) for k in range(4)],axis=1)
        assert hour.shape==(24,4);ws=np.hypot(hour[:,1],hour[:,2]);di=hour[:,0]*ws
        h=np.column_stack([hour,ws,di]);names=['BLH','U10','V10','RH2','WS10','DI_forecast_hour_product']
        feat={}
        for j,name in enumerate(names):
            for k in range(4):feat[f'GFS_{name}_block{k+1}_mean']=float(np.mean(h[k*6:k*6+6,j]))
            feat[f'GFS_{name}_mean24']=float(np.mean(h[:,j]))
        row['features']=feat;row['interpolated_valid_leads']=list(range(17,41));row['metric_note']='DI_forecast = mean hourly (forecast BLH × forecast wind10 speed); source statistical type unverified.'
    dump(OUT/'day_receipts'/f'{date:%Y-%m-%d}.json',row)
    return date.strftime('%Y-%m-%d'),ok

def download(limit=None):
    days=json.loads((OUT/'requested_dates.json').read_text(encoding='utf-8'));days=days[:limit] if limit is not None else days
    stopfile=OUT/'circuit_stop.json'
    if stopfile.exists():
        previous=json.loads(stopfile.read_text(encoding='utf-8'))
        if time.time()-previous['trip_epoch']<300:raise RuntimeError('Circuit cooldown <300s; service probe deferred')
        log_attempt(dict(event='new_bounded_run_after_cooldown',previous_trip=previous['reason'],utc=datetime.now(timezone.utc).isoformat()))
    existing=[x for x in days if (OUT/'day_receipts'/f"{x['target_date']}.json").exists() and json.loads((OUT/'day_receipts'/f"{x['target_date']}.json").read_text(encoding='utf-8')).get('complete')]
    pending=iter(x for x in days if x not in existing);start=time.monotonic();done=len(existing);good=len(existing)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={}
        def fill():
            while len(futures)<2 and not CIRCUIT.is_set():
                item=next(pending,None)
                if item is None:break
                futures[pool.submit(process_day,item['target_date'])]=item['target_date']
        fill()
        while futures:
            completed,_=wait(futures,return_when=FIRST_COMPLETED)
            for future in completed:
                del futures[future];date,ok=future.result();done+=1;good+=int(ok)
                rate=(done-len(existing))/max(time.monotonic()-start,1e-9)
                progress=dict(requested_days=len(days),date_receipts=done,successful_days=good,elapsed_seconds=round(time.monotonic()-start,1),days_per_minute=round(rate*60,2),latest_finished=date,circuit_open=CIRCUIT.is_set(),all_dates_scored=False)
                dump(OUT/'download_progress.json',progress)
                if done%10==0 or CIRCUIT.is_set() or done==len(days):print(json.dumps(progress,ensure_ascii=False),flush=True)
            fill()
    if CIRCUIT.is_set():
        stop=dict(trip_epoch=time.time(),trip_utc=STATE['trip_utc'],reason=STATE['reason'],date_receipts=done,requested_days=len(days),successful_days=good,automatic_restart=False)
        dump(stopfile,stop);dump(OUT/'download_run_complete.json',dict(**stop,all_first_fold_dates_requested=False));print('CIRCUIT OPEN:',STATE['reason'],flush=True);raise RuntimeError('GFS service circuit opened; inspect circuit_stop.json')
    if stopfile.exists():os.replace(stopfile,OUT/'previous_circuit_stop.json')
    dump(OUT/'download_run_complete.json',dict(requested_days=len(days),successful_days=good,complete_receipts=done,elapsed_seconds=round(time.monotonic()-start,1),all_first_fold_dates_requested=len(days)==len(json.loads((OUT/'requested_dates.json').read_text(encoding='utf-8')))))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    if sys.argv[1:] == ['prepare']:prepare()
    elif len(sys.argv)>1 and sys.argv[1]=='download':download(int(sys.argv[2]) if len(sys.argv)>2 else None)
    else:raise SystemExit('Usage: prepare | download [max target dates]')
