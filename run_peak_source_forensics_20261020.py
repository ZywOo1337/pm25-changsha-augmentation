"""Source diagnostics and simulated five-hour reconstruction, not a replacement
of the original PM25 prediction task. Unknown targets are never scored as truth.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor,as_completed
import argparse,hashlib,io,json,time
import numpy as np,pandas as pd
from catboost import CatBoostRegressor

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/peak_source_forensics_20261020'
ARCHIVE=ROOT/'outputs/copollutant_information_20261020';PREFIX=ROOT/'data/multicity_training_prefix_20261018'
OLD=ROOT/'outputs/oof_spatial_correction_20261019';CITIES=['长沙','湘潭','株洲'];POLS=['PM2.5','PM10'];HOURS=[0,1,2,3,16]
CAP='2021-02-21';SEEDS=[42,2026,3407];WINDOWS=[0,6]
FOLDS=[('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01',CAP)]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(p,obj):
    def default(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=default),encoding='utf-8')

def load_day(entry):
    assert entry['date']<=CAP
    a=np.full((24,3,2),np.nan)
    if not entry['parsed']:return a,None
    p=Path(entry['reused_path']) if entry.get('reused_path') else ARCHIVE/'raw'/f"china_cities_{entry['date'].replace('-','')}.csv"
    data=p.read_bytes();digest=hashlib.sha256(data).hexdigest();assert digest==entry['sha256']
    frame=pd.read_csv(io.BytesIO(data),usecols=['date','hour','type']+CITIES)
    assert (frame.date.astype(str)==entry['date'].replace('-','')).all()
    for k,pol in enumerate(POLS):
        part=frame[frame.type.eq(pol)];assert part.hour.is_unique and part.hour.between(0,23).all()
        values=part[CITIES].to_numpy(float);values[values<0]=np.nan
        a[part.hour.to_numpy(int),:,k]=values
    return a,(str(p.resolve()),digest)

def prepare():
    OUT.mkdir(exist_ok=False)
    protocol=dict(task='Historical source forensics and masked-hour imputation diagnostic; NOT new accuracy for the existing forecast/estimation model',
        numeric_cap=CAP,seeds=SEEDS,windows=WINDOWS,masked_hours=HOURS,window0='date00..date23',window6='date06..next-date05, sensitivity only; never asserted correct original window',
        raw_source='Already-downloaded archived city hourly PM2.5 and PM10; every file hash checked; no original final-table concentration used by reconstruction model',
        target_rule='Archived CS hourly PM2.5 mean with >=20 nonnegative finite hours; common eligibility for BOTH windows, plus all30 masked PM2.5/PM10 inputs present',
        model_inputs='Only same-date hours0,1,2,3,16 from3cities x2pollutants (30), their6 means and6 hour16-minus3 changes, annual sin/cos (44). No other same-day/next-day PM inputs.',
        physics_scope='Nonnegative outputs. PM10 is an auxiliary measurement. No daily PM25<=partial-hour PM10 constraint because windows differ; no spurious conservation claim.',
        split='Each outer fold keeps the existing cutoff=start-8days. Calibration ends cutoff-1day and spans180calendar days. Proper fit labels end calibration-start-9days. Shift6 target source timestamps remain within the cutoff and embargo.',
        uncertainty='95% split calibration of abs(error)/max(CS five-hour PM25 mean,20), rank ceil((n+1)*.95). Report actual later coverage; no independence/exchangeability guarantee for serial data.',
        parameters=dict(iterations=600,depth=5,learning_rate=.04,l2_leaf_reg=5,loss_function='RMSE',boosting_type='Ordered',bootstrap_type='Bayesian',thread_count=4,verbose=False,allow_writing_files=False,use_best_model=False),
        planned_tree_fits=18,naive='CS five-hour mean, evaluated on the exact same complete-date cohort',
        principal_question='Can three-city five-hour information reconstruct supported daily peaks, and what does it imply about the unsupported 2019-09-21 reference?',
        original_scores='Frozen C evaluated on all1089 dates AND source-coverage subgroups. Subgroup scores are diagnosis, not replacement headline scores.',
        decimal_grid='Descriptive indicator only: distance to an integer/n for n1..24 >1e-7. Not an imputation flag and never used to train or exclude a date.',
        original_reference_values_replaced=0,no_new_GAN=True,legacy_chemistry_and_GAN_artifacts_unchanged=True,original_RI_proxy_limit='NO2+MDA8 windows uncertified; not chemical conservation',
        repeated_historical_development=True,outer_test_access=False,new_primary_prediction_method=False)
    dump(OUT/'protocol_before_analysis.json',protocol)
    entries=js(ARCHIVE/'download_manifest.json');dates=np.array([r['date'] for r in entries]);assert dates.tolist()==pd.date_range('2015-03-01',CAP).strftime('%Y-%m-%d').tolist()
    arrays=[];hashes={str(ARCHIVE/'download_manifest.json'):sha(ARCHIVE/'download_manifest.json'),str(OLD/'all_daily_predictions.csv'):sha(OLD/'all_daily_predictions.csv'),str(Path(__file__).resolve()):sha(__file__)}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(a,source) in enumerate(pool.map(load_day,entries),1):
            arrays.append(a)
            if source:hashes[source[0]]=source[1]
            if i%500==0:print(f'hourly sources {i}/{len(entries)}',flush=True)
    hourly=np.stack(arrays);flat=hourly.reshape(-1,3,2);n=len(dates);means=np.full((n,2,3,2),np.nan);counts=np.zeros((n,2,3,2),int)
    for d in range(n):
        for k,offset in enumerate(WINDOWS):
            block=flat[d*24+offset:d*24+offset+24];count=np.isfinite(block).sum(0);counts[d,k]=count
            if len(block)<24:continue
            total=np.nansum(block,axis=0);means[d,k]=np.divide(total,count,out=np.full((3,2),np.nan),where=count>=20)
    selected=hourly[:,HOURS];partial_mean=selected.mean(1);change=selected[:,-1]-selected[:,-2]
    doy=pd.DatetimeIndex(dates).dayofyear.to_numpy();X=np.column_stack([selected.reshape(n,-1),partial_mean.reshape(n,-1),change.reshape(n,-1),np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
    feature_ok=np.isfinite(X).all(1);eligible=feature_ok&np.isfinite(means[:,:,0,0]).all(1)
    original=[]
    for city in CITIES:
        p=PREFIX/f'{city}.csv';hashes[str(p)]=sha(p);f=csv(p);assert f.Date.tolist()==dates.tolist();original.append(f)
    original_y=np.column_stack([f.PM25.to_numpy() for f in original])
    np.savez_compressed(OUT/'source_arrays.npz',dates=dates,hourly=hourly,means=means,counts=counts,X=X,feature_ok=feature_ok,eligible=eligible,original_y=original_y,partial_mean=partial_mean)
    names=[f'{CITIES[c]}_{pol}_hour{h}' for h in HOURS for c in range(3) for pol in POLS]+[f'{city}_{pol}_mean5h' for city in CITIES for pol in POLS]+[f'{city}_{pol}_hour16minus3' for city in CITIES for pol in POLS]+['annual_sin','annual_cos']
    assert len(names)==44;dump(OUT/'feature_names.json',names)
    rows=[]
    for i,date in enumerate(dates):
        for c,city in enumerate(CITIES):
            row=dict(date=date,city=city,original_PM25=original_y[i,c],mean5h=partial_mean[i,c,0],mean5h_PM10=partial_mean[i,c,1],
                coverage0=int(counts[i,0,c,0]),coverage6=int(counts[i,1,c,0]),archive_mean0=means[i,0,c,0],archive_mean6=means[i,1,c,0])
            values=[original[c][p].iloc[i] for p in ['PM25','MDA8','NO2']]
            for pol,v in zip(['PM25','MDA8','NO2'],values):row[pol+'_off_grid']=bool(min(abs(v-round(v*k)/k) for k in range(1,25))>1e-7)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/'all_city_day_source_comparisons.csv',index=False,encoding='utf-8-sig')
    joblist=[];splitinfo=[]
    for fold,start,end in FOLDS:
        cutoff=str(np.datetime64(start)-np.timedelta64(8,'D'));calend=str(np.datetime64(cutoff)-np.timedelta64(1,'D'));calstart=str(np.datetime64(calend)-np.timedelta64(179,'D'));propercut=str(np.datetime64(calstart)-np.timedelta64(9,'D'))
        train=np.flatnonzero(eligible&(dates<=propercut));cal=np.flatnonzero(eligible&(dates>=calstart)&(dates<=calend));ev=np.flatnonzero(eligible&(dates>=start)&(dates<=end));infer=np.flatnonzero(feature_ok&(dates>=start)&(dates<=end))
        assert len(train)>300 and len(cal)>=50 and len(ev)>200
        np.savez_compressed(OUT/f'split_{fold}.npz',train=train,calibration=cal,evaluation=ev,inference=infer)
        splitinfo.append(dict(fold=fold,proper_fit_end=propercut,calibration_start=calstart,calibration_end=calend,source_cutoff=cutoff,fit_n=len(train),calibration_n=len(cal),evaluation_n=len(ev),inference_n=len(infer)))
        for seed in SEEDS:
            for window in WINDOWS:joblist.append(dict(fold=fold,seed=seed,window=window))
    dump(OUT/'splits.json',splitinfo);dump(OUT/'jobs.json',joblist);dump(OUT/'source_hashes.json',hashes)
    dump(OUT/'prepared.json',dict(completed=True,days=n,source_files=len(hashes),eligible_days=int(eligible.sum()),five_hour_feature_days=int(feature_ok.sum()),original_labels_unchanged=True))

def worker(job):
    a=bank(OUT/'source_arrays.npz');sp=bank(OUT/f"split_{job['fold']}.npz");k=WINDOWS.index(job['window']);folder=OUT/f"models/fold_{job['fold']}/seed_{job['seed']}/window_{job['window']}";folder.mkdir(parents=True,exist_ok=False)
    tr,cal,ev,inf=[sp[n] for n in ['train','calibration','evaluation','inference']];X=a['X'];y=a['means'][:,k,0,0]
    params=js(OUT/'protocol_before_analysis.json')['parameters'];params['random_seed']=job['seed'];model=CatBoostRegressor(**params);beg=time.perf_counter()
    np.savez_compressed(folder/'fit_arrays.npz',X=X[tr],y=y[tr],dates=a['dates'][tr],indices=tr)
    model.fit(X[tr],y[tr]);model.save_model(str(folder/'model.cbm'));model.save_model(str(folder/'model.json'),format='json')
    pc=np.maximum(model.predict(X[cal]),0);scale=np.maximum(a['partial_mean'][:,0,0],20)
    residual=abs(y[cal]-pc)/scale[cal];rank=int(np.ceil((len(cal)+1)*.95));assert rank<=len(cal);q=float(np.sort(residual)[rank-1])
    p=np.maximum(model.predict(X[inf]),0);lower=np.maximum(p-q*scale[inf],0);upper=p+q*scale[inf]
    f=pd.DataFrame(dict(date=a['dates'][inf],prediction=p,lower95=lower,upper95=upper,naive5h=a['partial_mean'][inf,0,0],archive_reference=y[inf],
        original_table_reference=a['original_y'][inf,0],evaluated=np.isin(inf,ev),seed=job['seed'],fold=job['fold'],window=job['window']))
    f.to_csv(folder/'predictions.csv',index=False)
    np.savez_compressed(folder/'calibration.npz',indices=cal,prediction=pc,reference=y[cal],scale=scale[cal],scores=residual,q=q,rank=rank)
    result=dict(**job,completed=True,seconds=time.perf_counter()-beg,fit_n=len(tr),calibration_n=len(cal),evaluation_n=len(ev),inference_n=len(inf),
        fit_max_date=max(a['dates'][tr]),calibration_max_date=max(a['dates'][cal]),q95=q,rank=rank,eval_supplied_to_fit=False,final_table_values_used_by_fit=False,trees=model.tree_count_)
    dump(folder/'fit_receipt.json',result);return result

def train():
    receipts=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(worker,j) for j in js(OUT/'jobs.json')]):
            r=fut.result();receipts.append(r);print(json.dumps(r),flush=True);dump(OUT/'training_progress.json',dict(completed_jobs=len(receipts),total_jobs=18,receipts=receipts))
    dump(OUT/'training_complete.json',dict(completed=True,new_fits=len(receipts),receipts=receipts))

def collect():
    a=bank(OUT/'source_arrays.npz');dfs=[];metrics=[]
    for job in js(OUT/'jobs.json'):
        folder=OUT/f"models/fold_{job['fold']}/seed_{job['seed']}/window_{job['window']}";f=csv(folder/'predictions.csv');dfs.append(f);e=f[f.evaluated]
        for method in ['prediction','naive5h']:
            error=e[method]-e.archive_reference;high=e.archive_reference>75
            metrics.append(dict(**job,method=method,n=len(e),n_high=int(high.sum()),rmse=float(np.sqrt(np.mean(error**2))),mae=float(abs(error).mean()),
                bias=float(error.mean()),rmse_high=float(np.sqrt(np.mean(error[high]**2))) if high.any() else None,
                empirical_interval_coverage=float(((e.archive_reference>=e.lower95)&(e.archive_reference<=e.upper95)).mean()) if method=='prediction' else None,
                mean_interval_width=float((e.upper95-e.lower95).mean()) if method=='prediction' else None))
    daily=pd.concat(dfs,ignore_index=True);daily.to_csv(OUT/'all_reconstructions.csv',index=False);pd.DataFrame(metrics).to_csv(OUT/'reconstruction_fold_metrics.csv',index=False)
    pool=[]
    for (window,seed),g in daily[daily.evaluated].groupby(['window','seed']):
        for method in ['prediction','naive5h']:
            er=g[method]-g.archive_reference;hi=g.archive_reference>75
            pool.append(dict(window=int(window),seed=int(seed),method=method,n=len(g),n_high=int(hi.sum()),rmse=float(np.sqrt(np.mean(er**2))),mae=float(abs(er).mean()),
                rmse_high=float(np.sqrt(np.mean(er[hi]**2))),coverage=float(((g.archive_reference>=g.lower95)&(g.archive_reference<=g.upper95)).mean()) if method=='prediction' else np.nan))
    pools=pd.DataFrame(pool);pools.to_csv(OUT/'reconstruction_pooled_metrics.csv',index=False);pools.groupby(['window','method']).mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'reconstruction_three_seed_means.csv')
    peakdates=['2018-12-01','2019-09-21','2021-01-05'];daily[daily.date.isin(peakdates)].to_csv(OUT/'three_peak_reconstructions_all_seeds.csv',index=False)
    # Full-cohort source diagnostics of the unchanged original estimator.
    old=csv(OLD/'all_daily_predictions.csv');old=old[old.arm.eq('C_oof_simplex')].copy();d=csv(OUT/'all_city_day_source_comparisons.csv');cs=d[d.city.eq('长沙')].copy()
    old=old.merge(cs,on='date',validate='many_to_one');np.testing.assert_allclose(old.observed_pm25,old.original_PM25,atol=1e-10)
    groups=[]
    for seed,g in old.groupby('seed'):
        total=float(np.sum((g.predicted_pm25-g.observed_pm25)**2))
        for name,mask in [('all',np.ones(len(g),bool)),('coverage_ge20',g.coverage0>=20),('coverage_lt20',g.coverage0<20),('on_grid',~g.PM25_off_grid),('off_grid',g.PM25_off_grid)]:
            part=g[mask];er=part.predicted_pm25-part.observed_pm25;hi=part.observed_pm25>75
            groups.append(dict(seed=int(seed),group=name,n=len(part),n_high=int(hi.sum()),rmse=float(np.sqrt(np.mean(er**2))),
                rmse_high=float(np.sqrt(np.mean(er[hi]**2))) if hi.any() else np.nan,sse=float(np.sum(er**2)),sse_fraction=float(np.sum(er**2))/total))
    cohort=pd.DataFrame(groups);cohort.to_csv(OUT/'original_C_source_strata_each_seed.csv',index=False);cohort.groupby('group').mean(numeric_only=True).drop(columns='seed').to_csv(OUT/'original_C_source_strata_means.csv')
    cross=[]
    for city,g in d.groupby('city'):
        for covered in [True,False]:
            q=g[(g.coverage0>=20)==covered]
            cross.append(dict(city=city,coverage_ge20=covered,n=len(q),PM25_off_grid=int(q.PM25_off_grid.sum()),all3pollutants_off_grid=int((q.PM25_off_grid&q.MDA8_off_grid&q.NO2_off_grid).sum())))
    pd.DataFrame(cross).to_csv(OUT/'coverage_and_numeric_grid.csv',index=False)
    agreements=[]
    for city,g in d.groupby('city'):
        common=g.archive_mean0.notna()&g.archive_mean6.notna()
        for period,mask in [('past_pre2018',g.date<='2018-02-21'),('historical_evaluation',g.date>='2018-03-01')]:
            q=g[common&mask]
            for offset in WINDOWS:
                e=q[f'archive_mean{offset}']-q.original_PM25
                agreements.append(dict(city=city,period=period,window=offset,n=len(q),MAE=float(abs(e).mean()),RMSE=float(np.sqrt(np.mean(e**2))),median_absolute_difference=float(abs(e).median())))
    pd.DataFrame(agreements).to_csv(OUT/'same_cohort_window_agreement.csv',index=False)
    context=[]
    for date in peakdates:
        i=int(np.flatnonzero(a['dates']==date)[0])
        for c,city in enumerate(CITIES):
            vals=a['hourly'][i,:,c,0];v=vals[np.isfinite(vals)];n=len(v);orig=a['original_y'][i,c]
            context.append(dict(date=date,city=city,original_PM25=float(orig),known_hours=n,known_mean=float(v.mean()) if n else np.nan,
                known_max=float(v.max()) if n else np.nan,required_missing_hour_mean_if_24h_arithmetic=float((24*orig-v.sum())/(24-n)) if 0<n<24 else np.nan,
                archive_mean0=a['means'][i,0,c,0],archive_mean6=a['means'][i,1,c,0]))
    pd.DataFrame(context).to_csv(OUT/'three_peak_source_context.csv',index=False)
    print(pools.groupby(['window','method']).mean(numeric_only=True).drop(columns='seed').to_string())
    print(cohort.groupby('group').mean(numeric_only=True).drop(columns='seed').to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train','collect']);args=p.parse_args();globals()[args.action]()
