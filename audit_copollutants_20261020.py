"""Independent raw-file aggregation, feature reconstruction and JSON-tree replay."""
from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.venv_tabpfn_v2/Lib/site-packages'))
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='4'
import pandas as pd,numpy as np,json,hashlib,io,argparse
from concurrent.futures import ThreadPoolExecutor
import audit_shared_spatial_20261019 as shared
O=ROOT/'outputs/copollutant_information_20261020';CITIES=['长沙','湘潭','株洲'];TYPES=['CO','SO2','NO2','O3']
FOLDS=[('2017','2017-03-01','2018-02-28')]+shared.FOLDS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def bank(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def check():
    for manifest in ['source_hashes.json','input_hashes.json']:
        for p,h in read(O/manifest).items():assert sha(p)==h,p
def rebuild():
    source=[csv(ROOT/f'data/multicity_training_prefix_20261018/{c}.csv') for c in CITIES]
    a=shared.build(source);x=a['X'];dates=a['dates'];assert dates[-1]=='2021-02-21'
    raw=csv(O/'daily_copollutants.csv').set_index(['date','city','pollutant']);g=[];cov=[]
    for c in CITIES:
        for t in TYPES:
            rows=raw.xs((c,t),level=('city','pollutant')).loc[dates];g.append(rows.daily_mean.to_numpy());cov.append(rows.valid_hours.to_numpy()/24)
    g=np.array(g).T;cov=np.array(cov).T;ri=np.column_stack([g[:,4*j+2]+g[:,4*j+3] for j in range(3)])
    di=x[:,0,18]-x[:,1:,18].mean(1);chem=np.c_[g[:,2]-(g[:,6]+g[:,10])/2,di,ri[:,0]-ri[:,1:].mean(1)]
    changed=[f.copy() for f in source];changed[0].loc[1007,'PM25']+=100;b=shared.build(changed)
    np.testing.assert_array_equal(x[1000,0,:56],b['X'][1000,0,:56]);assert a['y'][1000,0]!=b['y'][1000,0]
    return a,g,cov,ri,chem
def raw_one(rec):
    day=rec['date'];assert day<='2021-02-21'
    if not rec['parsed']:return [(day,c,t,0,np.nan) for c in CITIES for t in TYPES]
    p=Path(rec['reused_path']) if 'reused_path' in rec else O/'raw'/f"china_cities_{day.replace('-','')}.csv"
    assert sha(p)==rec['sha256'];f=pd.read_csv(p,usecols=['date','hour','type']+CITIES)
    assert set(f.date.astype(str))=={day.replace('-','')};assert not f.duplicated(['hour','type']).any()
    result=[]
    for c in CITIES:
        for t in TYPES:
            values=[float(v) for v in f.loc[f.type.eq(t),c] if pd.notna(v) and np.isfinite(v) and float(v)>=0]
            result.append((day,c,t,len(values),sum(values)/len(values) if len(values)>=20 else np.nan))
    return result
def precheck():
    check();manifest=read(O/'download_manifest.json')
    assert len(manifest)==2185 and len({x['date'] for x in manifest})==2185
    with ThreadPoolExecutor(max_workers=4) as p:rows=[r for rr in p.map(raw_one,manifest) for r in rr]
    raw=pd.DataFrame(rows,columns=['date','city','pollutant','valid_hours','daily_mean']).set_index(['date','city','pollutant']).sort_index()
    saved=csv(O/'daily_copollutants.csv').set_index(['date','city','pollutant']).sort_index()
    pd.testing.assert_index_equal(raw.index,saved.index);np.testing.assert_array_equal(raw.valid_hours,saved.valid_hours)
    np.testing.assert_allclose(raw.daily_mean,saved.daily_mean,atol=1e-10,rtol=1e-12,equal_nan=True)
    a,g,cov,ri,chem=rebuild();dates=a['dates'];x=a['X'];ext=bank(O/'extra_covariates.npz')
    for name,v in [('means',g),('coverage',cov),('RIactual',ri),('chem',chem)]:np.testing.assert_allclose(ext[name],v,atol=1e-10,rtol=1e-12,equal_nan=True)
    for fold,start,end in FOLDS:
        ti=np.flatnonzero(dates<=str(np.datetime64(start)-np.timedelta64(8,'D')));vi=np.flatnonzero((dates>=start)&(dates<=end))
        extra=np.c_[g,ri];med=np.nanmedian(extra[ti],axis=0);fill=np.where(np.isnan(extra),med,extra);q=np.c_[x[:,0,:56],cov];e=np.c_[q,fill]
        tr=bank(O/f'inputs/{fold}/train.npz');ev=bank(O/f'inputs/{fold}/evaluation_NO_LABELS.npz')
        for name,v in [('Q',q),('E',e)]:
            np.testing.assert_array_equal(tr[name],v[ti]);np.testing.assert_array_equal(ev[name],v[vi])
        np.testing.assert_array_equal(tr['y'],a['y'][ti,0]);np.testing.assert_array_equal(tr['base'],a['base'][ti,0]);np.testing.assert_array_equal(tr['medians'],med)
        assert 'y' not in ev;np.testing.assert_array_equal(ev['dates'],dates[vi])
        assert (np.datetime64(dates[vi[0]])-np.datetime64(dates[ti[-1]]))==np.timedelta64(8,'D')
    dump(O/'input_audit.json',dict(verified=True,raw_days=2185,city_variable_days=len(raw),raw_files_with_valid_parse=sum(r['parsed'] for r in manifest),max_date='2021-02-21',target_current_PM_dependency_absent=True,train_only_medians=True,target_changes=0,fits=0))
    print('Input audit passed',flush=True)
def full():
    check();assert read(O/'input_audit.json')['verified'];a,g,cov,ri,chem=rebuild();dates=a['dates'];rows=[]
    for fold,start,end in FOLDS:
        ev=bank(O/f'inputs/{fold}/evaluation_NO_LABELS.npz');tr=bank(O/f'inputs/{fold}/train.npz')
        for seed in [42,2026,3407]:
            for arm in (['E'] if fold=='2017' else ['Q','E']):
                p=O/f'fits/{fold}/{seed}/{arm}';model=read(p/'model.json');saved=csv(p/'predictions_NO_LABELS.csv');rec=read(p/'receipt.json')
                pred=shared.json_predict(model,ev[arm]);raw=ev['base']+pred
                np.testing.assert_allclose(pred,saved.increment,atol=1e-9,rtol=1e-11);np.testing.assert_allclose(np.maximum(raw,0),saved.predicted_pm25,atol=1e-9,rtol=1e-11)
                assert len(model['oblivious_trees'])==rec['trees']==1200;assert rec['n_train']==len(tr['y'])
                assert sha(p/'predictions_NO_LABELS.csv')==rec['prediction_sha256']
                rows.append(dict(fold=fold,seed=seed,arm=arm,JSON_forward_error=float(abs(pred-saved.increment.to_numpy()).max())))
    meta_rows=[]
    for fold,start,end in shared.FOLDS:
        vi=np.flatnonzero((dates>=start)&(dates<=end));be=np.maximum(a['base'][vi,0],0)
        for seed in [42,2026,3407]:
            oof=pd.concat([csv(O/f'fits/{f}/{seed}/E/predictions_NO_LABELS.csv') for f,_,_ in FOLDS],ignore_index=True)
            oof=oof[oof.date<=str(np.datetime64(start)-np.timedelta64(8,'D'))];ii=np.searchsorted(dates,oof.date.to_numpy(str));base=np.maximum(a['base'][ii,0],0)
            med=np.nanmedian(chem[ii],0);cc=np.where(np.isnan(chem[ii]),med,chem[ii]);ce=np.where(np.isnan(chem[vi]),med,chem[vi]);mean=cc.mean(0);scale=cc.std(0);s=(a['y'][ii,0]-base).std()
            pe=csv(O/f'fits/{fold}/{seed}/E/predictions_NO_LABELS.csv').predicted_pm25.to_numpy()
            H=np.c_[(oof.predicted_pm25-base)/s,np.zeros(len(ii)),np.ones(len(ii)),(cc-mean)/scale];He=np.c_[(pe-be)/s,np.zeros(len(vi)),np.ones(len(vi)),(ce-mean)/scale];q=(a['y'][ii,0]-base)/s
            for kind in ['A','P']:
                p=O/f'meta/{fold}/{seed}/{kind}';m=bank(p/'model.npz');tr=bank(p/'fit_arrays.npz');sol=read(p/'solver.json');saved=csv(p/'predictions_NO_LABELS.csv');theta=m['theta']
                np.testing.assert_allclose(tr['H'],H,atol=1e-10);np.testing.assert_allclose(m['chem_medians'],med,atol=1e-10)
                np.testing.assert_allclose(m['mean'],mean,atol=1e-10);np.testing.assert_allclose(m['scale'],scale,atol=1e-10);np.testing.assert_allclose(m['s'],s)
                pred=np.maximum(be+s*(He@theta),0);np.testing.assert_allclose(pred,saved.predicted_pm25,atol=1e-9)
                active=np.array([theta[3]<0,theta[4]>0,theta[5]<0]);eta=.2 if kind=='P' else 0
                err=H@theta-q;obj=np.mean(err**2)+.01*np.sum(theta[3:]**2)+eta*np.sum(theta[3:][active]**2);grad=2*H.T@err/len(q);grad[3:]+=2*.01*theta[3:]+2*eta*theta[3:]*active
                v=theta[:2]-grad[:2];proj=np.maximum(v,0)
                if proj.sum()>1:
                    u=np.clip((v[0]-v[1]+1)/2,0,1);proj=np.array([u,1-u])
                kkt=max(abs(theta[:2]-proj).max(),abs(grad[2:]).max());assert kkt<=sol['KKT_limit'];np.testing.assert_allclose(obj,sol['objective'],atol=1e-10)
                meta_rows.append(dict(fold=fold,seed=seed,kind=kind,KKT=kkt,forward_error=float(abs(pred-saved.predicted_pm25).max())))
    pd.DataFrame(rows).to_csv(O/'tree_replay_audit.csv',index=False);pd.DataFrame(meta_rows).to_csv(O/'meta_replay_audit.csv',index=False)
    check();dump(O/'audit_receipt.json',dict(verified=True,tree_JSON_replays=len(rows),meta_replays=len(meta_rows),raw_input_audit=True,maximum_forward_error=max(r['JSON_forward_error'] for r in rows),fits=0,max_date='2021-02-21',target_changes=0))
    print('Model audit passed',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['precheck','full']);args=p.parse_args();globals()[args.action]()
