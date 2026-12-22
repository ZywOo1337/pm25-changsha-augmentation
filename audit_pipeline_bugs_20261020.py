"""Read-only source audit. Writes only to the new audit folder; never trains."""
from pathlib import Path
import ast
import hashlib
import json
import types
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import r2_score
from pm25_evaluation import scores

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/pipeline_bug_audit_20261020'
BASE = ROOT/'outputs/oof_spatial_correction_20261019'
STUDY = ROOT/'outputs/guarded_increment_20261020'
PREFIX = ROOT/'data/multicity_training_prefix_20261018'
CAP = '2021-02-21'
KINDS = dict(reference_kind='provided_final_table_unknown', day_window='unknown')
ENV = 'MDA8 NO2 BLH RH SLP SSR T2m TCC U10 V10 U100 V100 U500 V500 U850 V850 TP WS DI RI_proxy'.split()
CITIES = ['长沙', '湘潭', '株洲']
SOURCES = {}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def track(p):
    p=Path(p);h=sha(p);key=str(p.resolve())
    assert key not in SOURCES or SOURCES[key]==h
    SOURCES[key]=h
    return p
def js(p): return json.loads(track(p).read_text(encoding='utf-8-sig'))
def csv(p): return pd.read_csv(track(p),float_precision='round_trip')
def bank(p):
    with np.load(track(p),allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def dump(name,value):
    def convert(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=convert),encoding='utf-8')
def equal(a,b): np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-10)

def reproduce():
    def extract(file,names,scope):
        tree=ast.parse(track(ROOT/file).read_text(encoding='utf-8-sig'))
        body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
        assert len(body)==len(names)
        exec(compile(ast.Module(body=body,type_ignores=[]),file,'exec'),scope)
    scope=dict(np=np,linear_sum_assignment=linear_sum_assignment,r2_score=r2_score)
    extract('run_seasonal_hybrid_pilot_20261017.py',{'runs','event_metrics','metrics'},scope)
    wrap=dict(scope,base=types.SimpleNamespace(**{k:scope[k] for k in ['event_metrics','metrics']}))
    extract('run_peak_timing_priority_20261018.py',{'scores'},wrap)
    rows=[]
    for case,dates,y,p in [
        ('no_high_events',['2019-01-01','2019-01-02'],[20,25],[21,24]),
        ('two_day_gap_false_match',['2019-01-01','2019-01-03'],[100,0],[0,100]),
        ('two_day_gap_merges_events',['2019-01-01','2019-01-03'],[100,110],[100,110])]:
        dates=np.array(dates);y=np.array(y,float);p=np.array(p,float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                old,oe=wrap['scores'](dates,y,y,p,42,'toy','audit');error=None
            except ValueError as e:
                old=None;oe=[];error=str(e)
        new,ne=scores(dates,y,p,**KINDS)
        keys=['n_observed_events','n_matched_events','n_missed_events','n_false_predicted_events','matched_peak_time_mae']
        rows.append(dict(case=case,dates=dates.tolist(),y=y.tolist(),prediction=p.tolist(),legacy_error=error,
            legacy={k:old[k] for k in keys} if old else None,corrected={k:new[k] for k in keys},legacy_events=oe,corrected_events=ne))
    assert rows[0]['legacy_error'] and 'max()' in rows[0]['legacy_error'], rows[0]
    assert rows[1]['legacy']['n_matched_events']==1 and rows[1]['corrected']['n_matched_events']==0
    assert rows[2]['legacy']['n_observed_events']==1 and rows[2]['corrected']['n_observed_events']==2
    dump('legacy_bug_reproductions.json',rows)

def rebuild(frames):
    dates=frames[0].Date.to_numpy(str);ids=np.arange(7,len(dates));env=[];pm=[];local=[]
    for f in frames:
        assert f.Date.tolist()==dates.tolist()
        d=f.copy();d['RH']=d.RH.clip(0,100);d['WS']=np.hypot(d.U10,d.V10);d['DI']=d.BLH*d.WS;d['RI_proxy']=d.NO2+d.MDA8
        v=d.PM25.to_numpy();pm.append(v);e=d[ENV].to_numpy();env.append(e)
        # Explicit slices rather than relying on the runner's shift/rolling code.
        hist=np.array([[v[i-1],v[i-2],v[i-3],v[i-3:i].mean(),v[i-7:i].mean(),v[i-7:i].std()] for i in ids])
        local.append(np.column_stack([e[ids],hist,e[ids]-e[ids-1]]))
    X=np.zeros((len(ids),3,65));y=np.column_stack([p[ids] for p in pm]);base=np.empty_like(y)
    for c in range(3):
        peers=[i for i in range(3) if i!=c];h=[]
        for q in peers:h.extend([pm[q][ids-1],pm[q][ids-2],pm[q][ids-3],pm[q][ids-1]-pm[q][ids-2]])
        cur=np.column_stack([pm[q][ids] for q in peers]);base[:,c]=cur.mean(1)
        X[:,c,:56]=np.column_stack([local[c],*h,cur]);X[:,c,56+c]=1
        chem=np.mean([env[q][ids][:,[1,18,19]] for q in peers],axis=0)
        X[:,c,59:62]=chem;X[:,c,62:65]=env[c][ids][:,[1,18,19]]-chem
    return dict(dates=dates[ids],X=X,y=y,base=base)

def features():
    manifest=js(PREFIX/'source_manifest.json');assert manifest['numeric_cap']==CAP
    frames=[];quality=[]
    for city in CITIES:
        entry=next(e for e in manifest['workbooks'] if e['city']==city)
        p=PREFIX/f'{city}.csv';assert sha(track(p))==entry['prefix_sha256'];f=csv(p)
        assert f.Date.tolist()==pd.date_range('2015-03-01',CAP).strftime('%Y-%m-%d').tolist()
        assert np.isfinite(f.drop(columns='Date').to_numpy()).all()
        quality.append(dict(city=city,rows=len(f),duplicate_dates=int(f.Date.duplicated().sum()),negative_PM25=int((f.PM25<0).sum()),
            negative_MDA8=int((f.MDA8<0).sum()),RH_outside_0_100=int(((f.RH<0)|(f.RH>100)).sum()),target_provenance='unknown'))
        frames.append(f)
    a=rebuild(frames);maxerr=0
    for path,width in [('shared_spatial_pilot_20261019',59),('chemistry_spatial_pilot_20261019',65),('oof_spatial_correction_20261019',65)]:
        b=bank(ROOT/f'outputs/{path}/training_features.npz')
        for k in ['y','base']:equal(a[k],b[k])
        assert np.array_equal(a['dates'],b['dates']);equal(a['X'][:,:,:width],b['X'])
        maxerr=max(maxerr,float(np.max(abs(a['X'][:,:,:width]-b['X']))))
    perturb=[]
    for c in range(3):
        f=[t.copy() for t in frames];f[c].loc[1007,'PM25']+=11
        b=rebuild(f);equal(a['X'][1000,c],b['X'][1000,c]);equal(a['base'][1000,c],b['base'][1000,c])
        assert b['y'][1000,c]-a['y'][1000,c]==11
        perturb.append(dict(city=CITIES[c],current_target_not_in_own_inputs=True))
    dump('source_quality.json',quality)
    dump('feature_audit.json',dict(maximum_rebuild_error=maxerr,dates=list(a['dates'][[0,-1]]),shape=list(a['X'].shape),target_perturbation=perturb,
        current_neighbour_PM_allowed_for_same_day_estimation=True,upstream_CTGAN_leakage_cannot_be_audited=True))
    return a

def forward(model,X):
    x=X.astype(np.float32);result=np.zeros(len(x));mapping={r['feature_index']:r['flat_feature_index'] for r in model['features_info']['float_features']}
    for tree in model['oblivious_trees']:
        leaf=np.zeros(len(x),np.int64)
        for bit,s in enumerate(tree.get('splits') or []):
            assert s['split_type']=='FloatFeature'
            leaf+=(x[:,mapping[s['float_feature_index']]]>np.float32(s['border'])).astype(np.int64)*(2**bit)
        result+=np.asarray(tree['leaf_values'])[leaf]
    scale,bias=model['scale_and_bias'];assert len(bias)==1
    return scale*result+bias[0]

def models(a):
    rows=[];meta=[];dates=a['dates'];flatX=a['X'].reshape(-1,65);Y=a['y'].ravel();B=a['base'].ravel()
    old=csv(BASE/'all_daily_predictions.csv');latest=csv(STUDY/'all_daily_predictions.csv')
    old['fold']=old.fold.astype(str);latest['fold']=latest.fold.astype(str)
    for seed in [42,2026,3407]:
        for fold,start,end in [('2018','2018-03-01','2019-02-28'),('2019','2019-03-01','2020-02-29'),('2020','2020-03-01',CAP)]:
            cut=str(np.datetime64(start)-np.timedelta64(8,'D'));train=np.flatnonzero(dates<=cut);vi=np.flatnonzero((dates>=start)&(dates<=end))
            split=bank(BASE/f'splits/fold_{fold}/split.npz')
            assert np.array_equal(split['train_days'],train) and np.array_equal(split['evaluation_days'],vi)
            preds={}
            for arm,direct in [('L56_local',True),('R59_shared_residual',False)]:
                folder=BASE/f'final_experts/seed_{seed}/fold_{fold}/{arm}'
                ids=train*3 if direct else (train[:,None]*3+np.arange(3)).ravel()
                ids=ids[Y[ids]>=0];width=56 if direct else 59;fit=bank(folder/'fit_arrays.npz')
                equal(fit['X'],flatX[ids,:width]);equal(fit['y'],Y[ids] if direct else Y[ids]-B[ids]);equal(fit['weight'],np.ones(len(ids)))
                tree=forward(js(folder/'model.json'),flatX[vi*3,:width]);p=np.maximum(tree+(0 if direct else B[vi*3]),0)
                saved=csv(folder/'predictions.csv');assert saved.date.tolist()==dates[vi].tolist();equal(saved.observed_pm25,Y[vi*3]);equal(saved.predicted_pm25,p)
                preds[arm]=p
                rows.append(dict(seed=seed,fold=fold,arm=arm,train_end=cut,train_rows=len(ids),evaluation_rows=len(vi),maximum_forward_error=float(np.max(abs(saved.predicted_pm25-p)))))
            folder=BASE/f'meta_inputs/seed_{seed}/fold_{fold}';fit=bank(folder/'fit_arrays.npz');ev=bank(folder/'evaluation_inputs_NO_LABELS.npz')
            assert max(fit['dates'])<=cut
            assert ((fit['dates'].astype('datetime64[D]')-fit['expert_train_end'].astype('datetime64[D]'))>=np.timedelta64(8,'D')).all()
            assert ev['dates'].tolist()==dates[vi].tolist();assert 'y' not in ev and 'absolute_y' not in ev
            equal(ev['pD'],preds['L56_local']);equal(ev['pR'],preds['R59_shared_residual']);equal(ev['base'],np.maximum(a['base'][vi,0],0))
            index=pd.Index(dates).get_indexer(fit['dates']);assert (index>=0).all();equal(fit['absolute_y'],a['y'][index,0])
            model=bank(BASE/f'meta_models/seed_{seed}/fold_{fold}/C_oof_simplex/model.npz');theta=model['theta']
            assert len(theta)==2 and theta.min()>=-1e-9 and theta.sum()<=1+1e-9
            p=np.maximum(ev['base']+theta[0]*(ev['pD']-ev['base'])+theta[1]*(ev['pR']-ev['base']),0)
            for df in [old,latest]:
                part=df[df.seed.eq(seed)&df.fold.eq(fold)&df.arm.eq('C_oof_simplex')]
                assert part.date.tolist()==dates[vi].tolist();equal(part.observed_pm25,a['y'][vi,0]);equal(part.predicted_pm25,p)
            meta.append(dict(seed=seed,fold=fold,meta_fit_rows=len(index),meta_max_date=str(max(fit['dates'])),evaluation_rows=len(p),
                maximum_forward_error=float(np.max(abs(part.predicted_pm25-p))),simplex_weights=theta.tolist()))
            print(f'replayed seed={seed} fold={fold}',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'expert_replay.csv',index=False)
    pd.DataFrame(meta).to_csv(OUT/'simplex_replay.csv',index=False)
    return rows,meta

def compare_value(old,new):
    if new is None:return bool(pd.isna(old))
    if isinstance(new,str):return old==new
    return bool(np.isclose(old,new,atol=1e-10,rtol=1e-12))

def recompute(a):
    daily=csv(STUDY/'all_daily_predictions.csv');daily['fold']=daily.fold.astype(str)
    legacy=csv(STUDY/'fold_metrics.csv');legacy['fold']=legacy.fold.astype(str)
    oldevents=csv(STUDY/'event_metrics.csv');oldevents['fold']=oldevents.fold.astype(str)
    assert daily.date.max()<=CAP
    metrics=[];events=[];differences=[];checked=0
    for (seed,arm,fold),part in daily.groupby(['seed','arm','fold']):
        part=part.sort_values('date');ids=pd.Index(a['dates']).get_indexer(part.date);assert (ids>=0).all()
        equal(part.observed_pm25,a['y'][ids,0]);equal(part.observed_lag1,a['X'][ids,0,20])
        m,e=scores(part.date,part.observed_pm25,part.predicted_pm25,**KINDS)
        key=dict(seed=int(seed),arm=arm,fold=fold);metrics.append(dict(**key,**m));events.extend(dict(**key,**r) for r in e)
        prev=legacy[legacy.seed.eq(seed)&legacy.arm.eq(arm)&legacy.fold.eq(fold)];assert len(prev)==1
        for k,v in m.items():
            if k in prev:
                checked+=1
                if not compare_value(prev.iloc[0][k],v):differences.append(dict(**key,field=k,old=str(prev.iloc[0][k]),new=v))
        pe=oldevents[oldevents.seed.eq(seed)&oldevents.arm.eq(arm)&oldevents.fold.eq(fold)].sort_values('event_id')
        assert len(pe)==len(e)
        for (_,pr),er in zip(pe.iterrows(),e):
            for k,v in er.items():
                checked+=1
                if not compare_value(pr[k],v):differences.append(dict(**key,event_id=er['event_id'],field=k,old=str(pr[k]),new=v))
    pd.DataFrame(metrics).to_csv(OUT/'corrected_fold_metrics.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'corrected_event_metrics.csv',index=False)
    dump('existing_results_comparison.json',dict(groups=len(metrics),events=len(events),fields_compared=checked,differences=differences,
        unchanged=not differences,all_current_folds_contiguous=all(m['missing_calendar_days']==0 for m in metrics)))
    peaks=[]
    for (seed,fold),part in daily[daily.arm.eq('C_oof_simplex')].groupby(['seed','fold']):
        r=part.loc[part.observed_pm25.idxmax()]
        peaks.append(dict(seed=int(seed),fold=fold,date=r.date,reference_pm25=r.observed_pm25,predicted_pm25=r.predicted_pm25,error=r.predicted_pm25-r.observed_pm25,**KINDS))
    pd.DataFrame(peaks).to_csv(OUT/'retained_model_highest_peaks.csv',index=False)
    return len(metrics),len(events),len(differences)

def main():
    OUT.mkdir(exist_ok=True)
    reproduce();a=features();trees,meta=models(a);n,ne,nd=recompute(a)
    # Verify every source read by this audit is still unchanged.
    for p,h in SOURCES.items():assert sha(p)==h,p
    dump('source_hashes.json',SOURCES)
    result=dict(completed=True,numeric_cap=CAP,source_files_unchanged=len(SOURCES),expert_models_replayed=len(trees),meta_models_replayed=len(meta),
        fold_groups_recomputed=n,event_rows_recomputed=ne,changed_existing_fields=nd,training_runs=0,
        reproducible_bugs_fixed=['empty_high_event_handling','calendar_date_event_segmentation_and_matching'],
        isolated_peak_underestimation_fixed=False,upstream_target_provenance_recovered=False,
        model_forward_maximum_error=max(r['maximum_forward_error'] for r in trees+meta))
    dump('audit_receipt.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
