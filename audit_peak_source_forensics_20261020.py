"""Independent replay and source audit; never fits a model or changes a label."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, io
import numpy as np
import pandas as pd
from audit_pipeline_bugs_20261020 import forward

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/peak_source_forensics_20261020'
CITIES=['长沙','湘潭','株洲']; HOURS=[0,1,2,3,16]

def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def equal(a,b):np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10,equal_nan=True)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def raw(entry):
    block=np.full((24,3,2),np.nan)
    if not entry['parsed']:return block
    path=Path(entry.get('reused_path') or (ROOT/f"outputs/copollutant_information_20261020/raw/china_cities_{entry['date'].replace('-','')}.csv"))
    b=path.read_bytes();assert hashlib.sha256(b).hexdigest()==entry['sha256']
    frame=pd.read_csv(io.BytesIO(b),usecols=['date','hour','type']+CITIES)
    assert frame.date.astype(str).eq(entry['date'].replace('-','')).all()
    for pi,pol in enumerate(['PM2.5','PM10']):
        r=frame.loc[frame.type==pol,['hour']+CITIES].set_index('hour').reindex(range(24))
        v=r.to_numpy(float);v[v<0]=np.nan;block[:,:,pi]=v
    return block

def main():
    assert js(OUT/'training_complete.json')['new_fits']==18
    a=bank(OUT/'source_arrays.npz');dates=a['dates'];assert dates[-1]=='2021-02-21'
    entries=js(ROOT/'outputs/copollutant_information_20261020/download_manifest.json')
    assert [e['date'] for e in entries]==dates.tolist()
    with ThreadPoolExecutor(max_workers=4) as pool:hourly=np.stack(list(pool.map(raw,entries)))
    equal(hourly,a['hourly'])
    # Construct each window without the training runner's flattened slicing.
    means=np.full_like(a['means'],np.nan);counts=np.zeros_like(a['counts'])
    for d in range(len(dates)):
        for k in range(2):
            b=hourly[d] if k==0 else np.concatenate([hourly[d,6:],hourly[d+1,:6] if d+1<len(dates) else hourly[d,:0]])
            counts[d,k]=np.isfinite(b).sum(axis=0)
            if len(b)==24:
                for c in range(3):
                    for p in range(2):
                        v=b[:,c,p];v=v[np.isfinite(v)]
                        if len(v)>=20:means[d,k,c,p]=v.mean()
    equal(means,a['means']);equal(counts,a['counts'])
    columns=[]
    for h in HOURS:
        for c in range(3):
            for p in range(2):columns.append(hourly[:,h,c,p])
    partial=np.mean(hourly[:,HOURS],axis=1)
    for c in range(3):
        for p in range(2):columns.append(partial[:,c,p])
    for c in range(3):
        for p in range(2):columns.append(hourly[:,16,c,p]-hourly[:,3,c,p])
    doy=pd.to_datetime(dates).dayofyear.to_numpy()
    columns.extend([np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)])
    X=np.column_stack(columns);equal(X,a['X']);equal(partial,a['partial_mean'])
    feature_ok=np.all(np.isfinite(X),axis=1)
    eligible=feature_ok & np.all(np.isfinite(means[:,:,0,0]),axis=1)
    assert np.array_equal(feature_ok,a['feature_ok']) and np.array_equal(eligible,a['eligible'])
    peak_index=int(np.flatnonzero(dates=='2019-09-21')[0]);assert feature_ok[peak_index] and not eligible[peak_index]
    assert counts[peak_index,0,:,0].tolist()==[5,5,5]
    originals=[]
    for city in CITIES:
        f=csv(ROOT/f'data/multicity_training_prefix_20261018/{city}.csv')
        assert f.Date.tolist()==dates.tolist();originals.append(f.PM25.to_numpy())
    equal(np.column_stack(originals),a['original_y'])
    receipts=[];errors=[]
    for job in js(OUT/'jobs.json'):
        fold=job['fold'];k=[0,6].index(job['window']);seed=job['seed']
        sp=bank(OUT/f'split_{fold}.npz');tr,ca,ev,inf=[sp[v] for v in ['train','calibration','evaluation','inference']]
        start=f'{fold}-03-01';end={'2018':'2019-02-28','2019':'2020-02-29','2020':'2021-02-21'}[fold]
        cut=np.datetime64(start)-np.timedelta64(8,'D');calend=cut-np.timedelta64(1,'D');calstart=calend-np.timedelta64(179,'D');trainend=calstart-np.timedelta64(9,'D')
        date64=dates.astype('datetime64[D]')
        for name,mask in [('train',eligible&(date64<=trainend)),('calibration',eligible&(date64>=calstart)&(date64<=calend)),('evaluation',eligible&(dates>=start)&(dates<=end)),('inference',feature_ok&(dates>=start)&(dates<=end))]:
            assert np.array_equal(sp[name],np.flatnonzero(mask))
        assert set(tr).isdisjoint(ca) and set(tr).isdisjoint(inf) and set(ca).isdisjoint(inf)
        # Shifted targets end next morning; ensure no future source beyond each cutoff.
        assert date64[tr[-1]]+np.timedelta64(1,'D') < calstart-np.timedelta64(7,'D')
        assert date64[ca[-1]]+np.timedelta64(1,'D') <= cut
        fdir=OUT/f'models/fold_{fold}/seed_{seed}/window_{job["window"]}'
        fit=bank(fdir/'fit_arrays.npz');equal(fit['X'],X[tr]);equal(fit['y'],means[tr,k,0,0]);assert fit['dates'].tolist()==dates[tr].tolist();assert np.array_equal(fit['indices'],tr)
        model=js(fdir/'model.json');assert len(model['oblivious_trees'])==600
        pc=np.maximum(forward(model,X[ca]),0);pred=np.maximum(forward(model,X[inf]),0)
        saved=csv(fdir/'predictions.csv');cal=bank(fdir/'calibration.npz')
        assert saved.date.tolist()==dates[inf].tolist();equal(saved.prediction,pred);equal(pc,cal['prediction'])
        scale=np.maximum(partial[:,0,0],20);scores=np.abs(means[ca,k,0,0]-pc)/scale[ca]
        rank=int(np.ceil(.95*(len(ca)+1)));q=np.partition(scores,rank-1)[rank-1]
        equal(cal['scores'],scores);equal(cal['reference'],means[ca,k,0,0]);equal(cal['scale'],scale[ca]);equal(cal['q'],q);assert int(cal['rank'])==rank
        assert np.array_equal(cal['indices'],ca)
        equal(saved.lower95,np.maximum(0,pred-q*scale[inf]));equal(saved.upper95,pred+q*scale[inf])
        equal(saved.archive_reference,means[inf,k,0,0]);equal(saved.original_table_reference,a['original_y'][inf,0]);equal(saved.naive5h,partial[inf,0,0])
        assert np.array_equal(saved.evaluated.to_numpy(),np.isin(inf,ev))
        if fold=='2019':assert not saved.set_index('date').loc['2019-09-21','evaluated']
        errors.append(float(np.max(np.abs(saved.prediction-pred))))
        receipts.append(dict(**job,train_n=len(tr),calibration_n=len(ca),evaluation_n=len(ev),trees=600,max_replay_error=errors[-1]))
    # Recompute reported metrics using direct date joins, not collector helpers.
    results=csv(OUT/'all_reconstructions.csv');pools=csv(OUT/'reconstruction_pooled_metrics.csv')
    for row in pools.itertuples():
        g=results[(results.seed==row.seed)&(results.window==row.window)&results.evaluated]
        er=g[row.method].to_numpy()-g.archive_reference.to_numpy();hi=g.archive_reference.to_numpy()>75
        assert len(g)==row.n and hi.sum()==row.n_high
        equal(row.rmse,np.linalg.norm(er)/np.sqrt(len(er)));equal(row.mae,np.abs(er).mean());equal(row.rmse_high,np.linalg.norm(er[hi])/np.sqrt(hi.sum()))
        if row.method=='prediction':equal(row.coverage,((g.lower95<=g.archive_reference)&(g.upper95>=g.archive_reference)).mean())
    old=csv(ROOT/'outputs/oof_spatial_correction_20261019/all_daily_predictions.csv');old=old[old.arm=='C_oof_simplex']
    strata=csv(OUT/'original_C_source_strata_each_seed.csv');lookup=pd.Index(dates)
    for seed,g in old.groupby('seed'):
        assert len(g)==1089 and g.date.is_unique
        ids=lookup.get_indexer(g.date);assert (ids>=0).all();equal(g.observed_pm25,a['original_y'][ids,0])
        er=g.predicted_pm25.to_numpy()-g.observed_pm25.to_numpy();total=np.dot(er,er)
        for name,mask in [('all',np.ones(len(g),bool)),('coverage_ge20',counts[ids,0,0,0]>=20),('coverage_lt20',counts[ids,0,0,0]<20)]:
            row=strata[(strata.seed==seed)&(strata.group==name)].iloc[0]
            assert row['n']==mask.sum();equal(row['sse'],np.dot(er[mask],er[mask]));equal(row['rmse'],np.sqrt(np.mean(er[mask]**2)));equal(row['sse_fraction'],np.dot(er[mask],er[mask])/total)
        row=strata[(strata.seed==seed)&strata.group.isin(['coverage_ge20','coverage_lt20'])]
        equal(row.sse.sum(),total);equal(row.sse_fraction.sum(),1)
    frozen=js(OUT/'source_hashes.json')
    for p,h in frozen.items():assert digest(p)==h,p
    dump(OUT/'independent_verification.json',dict(passed=True,new_training_in_audit=0,models_replayed=18,max_forward_error=max(errors),
        raw_archives_independently_reparsed=sum(e['parsed'] for e in entries),frozen_source_hashes_unchanged=len(frozen),numeric_cap=str(dates[-1]),
        original_C_days_per_seed=1089,original_targets_replaced=0,unsupported_peak_used_as_training_or_scoring_truth=False,
        final_table_labels_used_for_reconstruction_fit=False,window6_is_sensitivity_only=True,outer_test_access=False,receipts=receipts))
    print(json.dumps(dict(passed=True,models=18,max_error=max(errors),hashes_checked=len(frozen))))

if __name__=='__main__':main()
